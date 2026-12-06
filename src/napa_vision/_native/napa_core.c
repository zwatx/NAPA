/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/*
 * Napa core: a sparse-sampling ("rake") AprilTag detector in portable C99.
 *
 * Pipeline per frame, level by level (each level doubles the sampling stride, except that an ordinary
 * pass skips from stride two straight to stride eight; see detect_pass):
 *   1. Rake: point-sample the image every 3/4 of the smallest cell. A tag's black border is one
 *      cell wide, so every border crossing contains a sample from its dark core. Coarser levels
 *      take every second (or fourth) sample of the level before.
 *   2. Threshold each sample against its 4x4-tile min/max over a 3x3 tile neighbourhood; on a
 *      stride-two pass, also against its 2x2 half tiles' neighbourhood (NAPA_HALF_CAP). Tiles
 *      without contrast are skipped outright: they cannot contain a tag edge. Rows of dark
 *      samples become runs (SIMD compare and bit masks), joined into blobs by union-find.
 *   3. Keep tag-sized, tag-shaped blobs; each one's extreme points give a rough quad.
 *   4. Fit each side to its full-resolution edge along the normal, decode once cheaply to reject
 *      non-tags, then refine coarse to fine and intersect the four lines for the corners.
 *   5. Sample the family's cell grid through the homography and decode. Multi-index hashing
 *      narrows the rotated codewords to those sharing a block with the payload.
 *   6. Repair the cases a plain fit gets wrong: a quiet zone darker than the background, a side
 *      or a corner fitted one cell out, and edges biased by clipped (saturated) exposure.
 *
 * The library exposes a plain C ABI and uses the C math library and POSIX or Windows threads.
 */

#ifdef NAPA_PROFILE
#define _POSIX_C_SOURCE 199309L
#include <time.h>
#endif
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

/* SSE2 is part of every x86-64 CPU; MSVC doesn't define __SSE2__, so check its macros too. */
#if !defined(NAPA_NO_SIMD) && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
#define NAPA_SSE2 1
#endif

#ifdef NAPA_SSE2
#include <emmintrin.h>
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <tmmintrin.h>
#if !defined(_MSC_VER)
#include <smmintrin.h>
#endif
#define NAPA_SSSE3_DISPATCH 1 /* SSSE3 isn't baseline x86-64: compiled per function, chosen at runtime */
#ifdef _MSC_VER
#include <intrin.h> /* clang-cl: __cpuid (see cpu_features) */
#endif
#endif
#elif defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
#include <arm_neon.h>
#endif

#include "napa_core.h"
#include "families.h"

/* ---------------------------------------------------------------- worker threads */

/* Optional workers for one detector (napa_set_threads). A job is n independent indices; the caller takes
 * indices too and returns once every index has run. Work is split so results never depend on which thread
 * ran an index, so outputs are identical at every thread count. Each index is told which thread runs it
 * (0 for the caller, 1.. for the workers), for jobs that keep scratch per thread. */
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#undef near /* legacy 16-bit pointer qualifiers that windows.h still defines; the core uses these names */
#undef far
typedef HANDLE napa_thread_t;
typedef SRWLOCK napa_mutex_t;
typedef CONDITION_VARIABLE napa_cond_t;
#define napa_mutex_init(m) (InitializeSRWLock(m), 0)
#define napa_mutex_destroy(m) ((void)0)
#define napa_mutex_lock(m) AcquireSRWLockExclusive(m)
#define napa_mutex_trylock(m) (TryAcquireSRWLockExclusive(m) != 0)
#define napa_mutex_unlock(m) ReleaseSRWLockExclusive(m)
#define napa_cond_init(c) (InitializeConditionVariable(c), 0)
#define napa_cond_destroy(c) ((void)0)
#define napa_cond_wait(c, m) SleepConditionVariableSRW(c, m, INFINITE, 0)
#define napa_cond_broadcast(c) WakeAllConditionVariable(c)
#else
#include <pthread.h>
typedef pthread_t napa_thread_t;
typedef pthread_mutex_t napa_mutex_t;
typedef pthread_cond_t napa_cond_t;
#define napa_mutex_init(m) pthread_mutex_init(m, NULL)
#define napa_mutex_destroy(m) pthread_mutex_destroy(m)
#define napa_mutex_lock(m) pthread_mutex_lock(m)
#define napa_mutex_trylock(m) (pthread_mutex_trylock(m) == 0)
#define napa_mutex_unlock(m) pthread_mutex_unlock(m)
#define napa_cond_init(c) pthread_cond_init(c, NULL)
#define napa_cond_destroy(c) pthread_cond_destroy(c)
#define napa_cond_wait(c, m) pthread_cond_wait(c, m)
#define napa_cond_broadcast(c) pthread_cond_broadcast(c)
#endif

/* Sampling and dispatch tuned for Linux on AArch64. */
#if defined(__linux__) && defined(__aarch64__)
#define NAPA_LINUX_AARCH64 1
#endif

#define NAPA_MAX_THREADS 16
#define NAPA_MAX_SIDE 30000 /* the largest image width or height accepted */

typedef struct napa_pool {
    int workers; /* threads besides the caller */
    napa_thread_t thread[NAPA_MAX_THREADS];
    napa_mutex_t lock;
    napa_mutex_t owner; /* held by the one caller using the workers */
    napa_cond_t work, done_cond, progress; /* progress: pool_mark, for jobs waiting on lower indices (pool_await) */
    void (*fn)(void *ctx, int index, int worker);
    void *ctx;
    struct napa_pool_worker { struct napa_pool *pool; int id; } arg[NAPA_MAX_THREADS];
    int jobs, next, done, stop;
    unsigned generation;
} napa_pool;

#if !defined(_WIN32) && (defined(__GNUC__) || defined(__clang__))
#define NAPA_ATOMIC_POOL 1
#endif

#ifdef NAPA_ATOMIC_POOL
/* The first job is published under the mutex. An extension publishes its additional
 * indices after its caller has filled the context those indices will see. */
static int pool_claim(napa_pool *pool) {
    for (;;) {
        int index = __atomic_load_n(&pool->next, __ATOMIC_RELAXED);
        const int jobs = __atomic_load_n(&pool->jobs, __ATOMIC_ACQUIRE);
        if (index >= jobs) return -1;
        if (__atomic_compare_exchange_n(&pool->next, &index, index + 1, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) return index;
    }
}

/* Keep at least one claimed index unreported until this worker stops claiming.
 * The caller can't replace the job while an earlier drain still has its context. */
static void pool_drain(napa_pool *pool, int worker) {
    int index = pool_claim(pool);
    if (index < 0) return;
    void (*fn)(void *, int, int) = pool->fn;
    void *ctx = pool->ctx;
    int completed = 0;
    napa_mutex_unlock(&pool->lock);
    do {
        fn(ctx, index, worker);
        completed++;
        index = pool_claim(pool);
    } while (index >= 0);
    napa_mutex_lock(&pool->lock);
#if defined(NAPA_LINUX_AARCH64) && defined(__aarch64__)
    __atomic_store_n(&pool->done, pool->done + completed, __ATOMIC_RELEASE);
#else
    pool->done += completed;
#endif
    if (pool->done == pool->jobs) napa_cond_broadcast(&pool->done_cond);
}
#else
/* Run indices of the current job until none are left. Called with the lock held; returns with it held. */
static void pool_drain(napa_pool *pool, int worker) {
    while (pool->next < pool->jobs) {
        int index = pool->next++;
        void (*fn)(void *, int, int) = pool->fn;
        void *ctx = pool->ctx;
        napa_mutex_unlock(&pool->lock);
        fn(ctx, index, worker);
        napa_mutex_lock(&pool->lock);
        if (++pool->done == pool->jobs) napa_cond_broadcast(&pool->done_cond);
    }
}

#endif

#if defined(_WIN32)
static DWORD WINAPI pool_worker(LPVOID arg) {
#else
static void *pool_worker(void *arg) {
#endif
    napa_pool *pool = ((struct napa_pool_worker *)arg)->pool;
    const int id = ((struct napa_pool_worker *)arg)->id;
    unsigned seen = 0;
    napa_mutex_lock(&pool->lock);
    for (;;) {
        while (!pool->stop && pool->generation == seen) napa_cond_wait(&pool->work, &pool->lock);
        if (pool->stop) break;
        seen = pool->generation;
        pool_drain(pool, id);
    }
    napa_mutex_unlock(&pool->lock);
    return 0;
}

static void pool_destroy(napa_pool *pool) {
    if (pool == NULL) return;
    napa_mutex_lock(&pool->lock);
    pool->stop = 1;
    napa_cond_broadcast(&pool->work);
    napa_mutex_unlock(&pool->lock);
    for (int i = 0; i < pool->workers; i++) {
#if defined(_WIN32)
        WaitForSingleObject(pool->thread[i], INFINITE);
        CloseHandle(pool->thread[i]);
#else
        pthread_join(pool->thread[i], NULL);
#endif
    }
    napa_cond_destroy(&pool->work);
    napa_cond_destroy(&pool->done_cond);
    napa_cond_destroy(&pool->progress);
    napa_mutex_destroy(&pool->lock);
    napa_mutex_destroy(&pool->owner);
    free(pool);
}

/* A pool with `workers` threads besides the caller, or NULL if threads can't be started. */
static napa_pool *pool_create(int workers) {
    napa_pool *pool = (napa_pool *)calloc(1, sizeof(napa_pool));
    if (pool == NULL) return NULL;
    /* Initialized in order; on a failure, undo the ones before it (pool_destroy assumes all five). */
    int ready = 0;
    if (napa_mutex_init(&pool->lock) == 0) ready++;
    if (ready == 1 && napa_mutex_init(&pool->owner) == 0) ready++;
    if (ready == 2 && napa_cond_init(&pool->work) == 0) ready++;
    if (ready == 3 && napa_cond_init(&pool->done_cond) == 0) ready++;
    if (ready == 4 && napa_cond_init(&pool->progress) == 0) ready++;
    if (ready < 5) {
        if (ready > 3) napa_cond_destroy(&pool->done_cond);
        if (ready > 2) napa_cond_destroy(&pool->work);
        if (ready > 1) napa_mutex_destroy(&pool->owner);
        if (ready > 0) napa_mutex_destroy(&pool->lock);
        free(pool);
        return NULL;
    }
    for (int i = 0; i < workers; i++) {
        pool->arg[i].pool = pool, pool->arg[i].id = i + 1;
#if defined(_WIN32)
        pool->thread[i] = CreateThread(NULL, 0, pool_worker, &pool->arg[i], 0, NULL);
        int failed = pool->thread[i] == NULL;
#else
        int failed = pthread_create(&pool->thread[i], NULL, pool_worker, &pool->arg[i]) != 0;
#endif
        if (failed) {
            pool_destroy(pool); /* joins the ones already started */
            return NULL;
        }
        pool->workers = i + 1;
    }
    return pool;
}

/* fn(ctx, i, worker) for every i in [0, n), across the pool and the calling thread; serial without a pool. A detector
 * must not be used from two threads at once (its scratch is shared), but if it is, the second caller runs its
 * job alone rather than taking over the workers mid-job, which could otherwise wait forever. */
static void pool_run(napa_pool *pool, void (*fn)(void *, int, int), void *ctx, int n) {
    if (pool == NULL || n <= 1 || !napa_mutex_trylock(&pool->owner)) {
        for (int i = 0; i < n; i++) fn(ctx, i, 0);
        return;
    }
    napa_mutex_lock(&pool->lock);
    pool->fn = fn, pool->ctx = ctx;
    pool->jobs = n, pool->next = 0, pool->done = 0;
    pool->generation++;
    napa_cond_broadcast(&pool->work);
    pool_drain(pool, 0);
#if defined(NAPA_ATOMIC_POOL) && defined(NAPA_LINUX_AARCH64) && defined(__aarch64__)
    /* The caller often finishes just before another worker publishes the
     * final result. Give that handoff a short window before sleeping in the
     * kernel. Pool threads remain asleep between jobs as usual. */
    if (pool->done < pool->jobs) {
        const int jobs = pool->jobs;
        napa_mutex_unlock(&pool->lock);
        for (int i = 0; i < 512; i++) {
            if (__atomic_load_n(&pool->done, __ATOMIC_ACQUIRE) >= jobs) break;
            __asm__ volatile("yield");
        }
        napa_mutex_lock(&pool->lock);
    }
#endif
    while (pool->done < pool->jobs) napa_cond_wait(&pool->done_cond, &pool->lock);
    napa_mutex_unlock(&pool->lock);
    napa_mutex_unlock(&pool->owner);
}

/* Set *flag from inside an index of the pool's current job (or serially, pool NULL), for indices in pool_await. */
static void pool_mark(napa_pool *pool, int *flag) {
    if (pool == NULL) {
        *flag = 1;
        return;
    }
    napa_mutex_lock(&pool->lock);
    *flag = 1;
    napa_cond_broadcast(&pool->progress);
    napa_mutex_unlock(&pool->lock);
}

/* Wait until flags[from..to) are all set by pool_mark. Only for flags that lower indices of the same job set: those
 * were handed out first, so they are running or done (serially, done), and the wait always ends. */
static void pool_await(napa_pool *pool, const int *flags, int from, int to) {
    if (pool == NULL) return;
    napa_mutex_lock(&pool->lock);
    for (int i = from; i < to; i++)
        while (!flags[i]) napa_cond_wait(&pool->progress, &pool->lock);
    napa_mutex_unlock(&pool->lock);
}

/* From inside an index of the pool's current job (ctx): add n more indices to it. Returns 0, adding none, when the
 * job is not running on the pool (pool_run ran it serially, for a fixed count). */
static int pool_extend(napa_pool *pool, const void *ctx, int n) {
    if (pool == NULL) return 0;
    napa_mutex_lock(&pool->lock);
    const int on_pool = pool->ctx == ctx && pool->done < pool->jobs;
    if (on_pool) {
        /* Workers that ran out of indices sleep until the generation changes: start a new one so they take part. */
#ifdef NAPA_ATOMIC_POOL
        __atomic_store_n(&pool->jobs, pool->jobs + n, __ATOMIC_RELEASE);
#else
        pool->jobs += n;
#endif
        pool->generation++;
        napa_cond_broadcast(&pool->work);
    }
    napa_mutex_unlock(&pool->lock);
    return on_pool;
}

/* The builtin is one instruction on ARM64 and x86 with POPCNT, but a library call on baseline x86-64. */
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__POPCNT__) || !(defined(__x86_64__) || defined(__i386__)))
#define napa_popcount64(x) __builtin_popcountll(x)
#else
static int napa_popcount64(uint64_t x) {
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0f0f0f0f0f0f0f0fULL;
    return (int)((x * 0x0101010101010101ULL) >> 56);
}
#endif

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

/* Candidate stages retain the trace's numeric values; waiting for neck splitting has no trace event. */
enum {
    CANDIDATE_UNTRIED = 0,
    CANDIDATE_WAITING_FOR_NECKS = 1,
    CANDIDATE_SKIPPED = 5,
    CANDIDATE_ROUGH_REJECTED = 6,
    CANDIDATE_FIT_FAILED = 7,
    CANDIDATE_DECODE_FAILED = 8,
    CANDIDATE_REFINE_FIT_FAILED = 9,
    CANDIDATE_REFINE_DECODE_FAILED = 10,
    CANDIDATE_DUPLICATE = 11,
    CANDIDATE_DECODED = 12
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
    int recommended_hamming; /* the default correction: chance matches no likelier than tag36h11's at 3 */
    int soft_hamming; /* families whose default corrects fewer bits than 3: the most bits a soft correction may fix */
    int piece_hamming; /* split_touching: the most bits a piece may correct, or -1 if pieces aren't decoded */
    double cells;      /* width as a double */
    double border_depth[2][BORDER_PROFILE_SAMPLES]; /* profile positions measured from either side */
    double fill_limit; /* largest dark fraction a blob may have of its grown quad */
    double bias_slack; /* border_bias's side-agreement tolerance, relative to tag36h11's */
    int8_t cell[64];   /* each bit's grid index, most significant first */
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

/* A worker starts this candidate with an empty lens memo. If it would miss the preceding
 * serial memo on its first query, the two memo histories coincide from then on. */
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
    uint8_t *half; /* a level of half tiles (level_half): HALF_ROWS rows of row / 2 + 67 bytes, see threshold_index_impl */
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
    int popcnt; /* the CPU has POPCNT: label with threshold_index_popcnt */
#ifdef NAPA_SSSE3_DISPATCH
    int ssse3;
#endif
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
#ifdef NAPA_LENS_REPLAY_DIAGNOSTICS
    uint64_t lens_replay_counts[8];
#endif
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
    int ssse3, popcnt; /* the CPU supports SSSE3, POPCNT (x86 only; read once at creation) */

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
    uint64_t *level_bits; /* row-pair labelling: every labelled row's dark bits, (lw + 63) / 64 + 1 words a row */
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

/* ---------------------------------------------------------------- family */

static uint64_t rotate_bits(const uint64_t code, const int8_t *perm, int nbits) {
    uint64_t out = 0;
    for (int k = 0; k < nbits; k++) out = (out << 1) | ((code >> (nbits - 1 - perm[k])) & 1u);
    return out;
}

static void free_index(code_index *ix) {
    for (int b = 0; b < 6; b++) {
        free(ix->start[b]);
        free(ix->list[b]);
        ix->start[b] = NULL, ix->list[b] = NULL;
    }
}

/* Split nbits into `blocks` blocks of bits (low bits first; the larger blocks last) and index every
 * rotated code by each block's value. Returns -1 if out of memory. */
static int build_index(code_index *ix, const uint64_t *codes, int n, int nbits, int blocks, int probe) {
    ix->blocks = blocks;
    ix->probe = probe;
    for (int b = 0, shift = 0; b < blocks; b++) {
        ix->shift[b] = shift;
        ix->bits[b] = nbits / blocks + (b >= blocks - nbits % blocks ? 1 : 0);
        shift += ix->bits[b];
        size_t buckets = (size_t)1 << ix->bits[b];
        uint32_t *st = (uint32_t *)calloc(buckets + 1, sizeof(uint32_t));
        uint32_t *ls = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
        ix->start[b] = st, ix->list[b] = ls;
        if (st == NULL || ls == NULL) return -1;
        uint64_t m = buckets - 1;
        for (int i = 0; i < n; i++) st[((codes[i] >> ix->shift[b]) & m) + 1]++;
        for (size_t v = 0; v < buckets; v++) st[v + 1] += st[v];
        /* Fill each bucket in code order, using the next bucket's start as a cursor, then shift back. */
        for (int i = 0; i < n; i++) ls[st[(codes[i] >> ix->shift[b]) & m]++] = (uint32_t)i;
        for (size_t v = buckets; v > 0; v--) st[v] = st[v - 1];
        st[0] = 0;
    }
    return 0;
}

/* Index of the rotated code nearest `code` within max_bits (at most 5), the first in table order on a tie, or -1.
 * A code within the family's max_hamming is the only one that near (codes are 2 * max_hamming + 1 apart), so the
 * search stops there; a farther match must be compared with every other code within max_bits. */
static int nearest_code(napa_detector *det, uint64_t code, int max_bits, int *distance) {
    family_layout *L = &det->fam;
    const code_index *ix = max_bits <= 3 ? &L->index3 : &L->index5;
    /* Wider buckets repeat enough reads to justify stamping. In the unique-match
     * path or with narrow probe buckets, repeating a popcount is cheaper. */
    const int use_stamp = max_bits > L->max_hamming && !ix->probe;
    if (use_stamp && ++L->stamp_now == 0) {
        memset(L->stamp, 0, sizeof(uint32_t) * (size_t)L->nrot);
        L->stamp_now = 1;
    }
    int best = -1, best_d = max_bits + 1;
    for (int b = 0; b < ix->blocks; b++) {
        const uint32_t *st = ix->start[b];
        const uint32_t *ls = ix->list[b];
        uint64_t v0 = (code >> ix->shift[b]) & (((uint64_t)1 << ix->bits[b]) - 1);
        for (int flip = -1; flip < (ix->probe ? ix->bits[b] : 0); flip++) {
            uint64_t v = flip < 0 ? v0 : v0 ^ ((uint64_t)1 << flip);
            for (uint32_t e = st[v]; e < st[v + 1]; e++) {
                uint32_t i = ls[e];
                if (use_stamp) {
                    if (L->stamp[i] == L->stamp_now) continue;
                    L->stamp[i] = L->stamp_now;
                }
                int d = napa_popcount64(code ^ L->codes[i]);
                if (d <= L->max_hamming && d <= max_bits) {
                    *distance = d;
                    return (int)i;
                }
                if (d < best_d || (d == best_d && (int)i < best)) best = (int)i, best_d = d;
            }
        }
    }
    if (best >= 0) *distance = best_d;
    return best;
}

static int errors_connected(const family_layout *L, uint64_t diff);

static const napa_family *find_family(const char *name) {
    if (name == NULL) return NULL;
    for (int i = 0; i < NAPA_FAMILY_COUNT; i++)
        if (strcmp(napa_families[i].name, name) == 0) return &napa_families[i];
    return NULL;
}

static void free_family(family_layout *L) {
    free(L->codes);
    free(L->ids);
    free(L->rotations);
    free(L->stamp);
    free_index(&L->index3);
    free_index(&L->index5);
}

/* Geometry and correction limits need no code tables, including for metadata-only queries. */
static int init_layout(family_layout *L, const napa_family *f, int8_t perm[64]) {
    memset(L, 0, sizeof *L);
    L->f = f;
    L->width = f->width, L->nbits = f->nbits, L->ncodes = f->ncodes, L->nrot = 4 * f->ncodes;
    L->cells = f->width;
    for (int j = 0; j < BORDER_PROFILE_SAMPLES; j++) {
        double t = (-0.5 + 2.0 * j / (BORDER_PROFILE_SAMPLES - 1)) / L->cells;
        L->border_depth[0][j] = t;
        L->border_depth[1][j] = 1 - t;
    }
    /* Each side's clipping estimate averages about (width - 2) / 2 border measurements: allow its noise. */
    L->bias_slack = sqrt(6.0 / (f->width - 2));
    L->max_hamming = (f->min_distance - 1) / 2;
    L->mask = f->nbits == 64 ? ~(uint64_t)0 : (((uint64_t)1 << f->nbits) - 1);
    int lo = 0, hi = f->width - 1;
    for (int k = 0; k < f->nbits; k++) {
        lo = f->x[k] < lo ? f->x[k] : lo, lo = f->y[k] < lo ? f->y[k] : lo;
        hi = f->x[k] > hi ? f->x[k] : hi, hi = f->y[k] > hi ? f->y[k] : hi;
    }
    L->outer = -lo, L->grid = hi - lo + 1;
    if (L->outer != hi - (f->width - 1) || L->grid > 16 || f->nbits > 64) return -1; /* not symmetric */
    for (int i = 0; i < L->grid + 2; i++)
        L->cell_center[i] = (i - L->outer - 0.5) / L->cells;
    for (int k = 0; k < f->nbits; k++) {
        int gx = f->x[k] + L->outer, gy = f->y[k] + L->outer;
        L->cell[k] = (int8_t)(gy * L->grid + gx);
        L->is_data[gy * L->grid + gx] = 1;
    }
    for (int k = 0; k < f->nbits; k++) {
        int gx = L->cell[k] % L->grid, gy = L->cell[k] / L->grid;
        /* Turned 90 degrees counter-clockwise, as numpy's rot90: out[y][x] = in[x][grid - 1 - y]. */
        int src = gx * L->grid + (L->grid - 1 - gy);
        perm[k] = -1;
        for (int j = 0; j < f->nbits; j++)
            if (L->cell[j] == src) perm[k] = (int8_t)j;
        if (perm[k] < 0) return -1; /* a layout that doesn't rotate onto itself */
        for (int j = 0; j < f->nbits; j++) {
            int dx = L->cell[j] % L->grid - gx, dy = L->cell[j] / L->grid - gy;
            if (j != k && dx >= -1 && dx <= 1 && dy >= -1 && dy <= 1) L->near[k] |= (uint64_t)1 << (f->nbits - 1 - j);
        }
    }
    /* How likely a random pattern is to fall within h bits of some rotated code: nrot * sum_k C(n, k) / 2^n,
     * with three-bit corrections counted only for touching cells (errors_connected). Recommend the
     * largest h whose chance is at most 1e-4, about three times tag36h11's at its default of 3. */
    double placements[4] = {1, f->nbits, 0.5 * f->nbits * (f->nbits - 1), 0};
    for (int a = 0; a < f->nbits; a++)
        for (int b = a + 1; b < f->nbits; b++)
            for (int c = b + 1; c < f->nbits; c++) {
                uint64_t bits = ((uint64_t)1 << (f->nbits - 1 - a)) | ((uint64_t)1 << (f->nbits - 1 - b)) |
                                ((uint64_t)1 << (f->nbits - 1 - c));
                placements[3] += errors_connected(L, bits);
            }
    double chance = 0;
    L->piece_hamming = -1;
    for (int h = 0; h <= 3 && h <= L->max_hamming; h++) {
        chance += L->nrot * placements[h] / ldexp(1.0, f->nbits);
        if (h == 0 || chance <= 1e-4) L->recommended_hamming = h;
        /* split_touching proposes many more blobs, mostly not tags: its pieces may correct only as many
         * bits as keep chance matches no likelier than tag36h11's at 2 (2.3e-5). Short codes (tag16h5,
         * the 21h7 families) match random pieces too often even exactly, and aren't split. */
        if (h <= 2 && chance <= 2.5e-5) L->piece_hamming = h;
        if (chance > 1e-4) break;
    }
    /* Families that can't afford three hard corrections get soft ones (decode_quad), up to 3 bits. */
    int cap = L->max_hamming < 3 ? L->max_hamming : 3;
    L->soft_hamming = L->recommended_hamming < cap ? cap : 0;
    return 0;
}

/* Allocate and populate the tables only when creating a detector. */
static int load_family(family_layout *L, const napa_family *f) {
    int8_t perm[64];
    if (init_layout(L, f, perm) != 0) return -1;
    L->codes = (uint64_t *)malloc(sizeof(uint64_t) * (size_t)L->nrot);
    L->ids = (int32_t *)malloc(sizeof(int32_t) * (size_t)L->nrot);
    L->rotations = (int8_t *)malloc((size_t)L->nrot);
    L->stamp = (uint32_t *)calloc((size_t)L->nrot, sizeof(uint32_t));
    if (L->codes == NULL || L->ids == NULL || L->rotations == NULL || L->stamp == NULL) return -1;
    int max_dark = 0;
    for (int id = 0; id < f->ncodes; id++) {
        /* Napa reads reversed families on the inverted image, where a printed white cell is dark. */
        uint64_t code = f->reversed ? ~f->codes[id] & L->mask : f->codes[id];
        int dark = 0;
        for (int k = 0; k < f->nbits; k++) {
            int gx = L->cell[k] % L->grid - L->outer, gy = L->cell[k] / L->grid - L->outer;
            int inside = gx > 0 && gy > 0 && gx < f->width - 1 && gy < f->width - 1;
            dark += inside && !((code >> (f->nbits - 1 - k)) & 1);
        }
        max_dark = dark > max_dark ? dark : max_dark;
        for (int rot = 0; rot < 4; rot++) {
            int index = rot * f->ncodes + id;
            L->codes[index] = code;
            L->ids[index] = id;
            L->rotations[index] = (int8_t)rot;
            code = rotate_bits(code, perm, f->nbits);
        }
    }
    /* Interior cells that aren't data (tagCustom48h12's centre) are left blank on the official artwork:
     * printed white, they're dark on the inverted image. Count them as dark. */
    for (int gy = 1; gy < f->width - 1; gy++)
        for (int gx = 1; gx < f->width - 1; gx++) max_dark += !L->is_data[(gy + L->outer) * L->grid + gx + L->outer];
    /* A tag36h11 tag is at most 54/64 dark (every code has at least 10 white payload cells); blobs are
     * rejected above 0.95 of the grown quad. Other families keep the same slack over their own bound. */
    int dark_cells = 4 * (f->width - 1) + max_dark;
    L->fill_limit = 0.95 + ((double)dark_cells / (f->width * f->width) - 54.0 / 64.0);
    if (build_index(&L->index3, L->codes, L->nrot, f->nbits, 4, 0) != 0) return -1;
    /* For wider codes or larger tables, probe three blocks including every one-bit change.
     * Five errors leave at least one block with at most one wrong bit. Narrower codes
     * use six exact blocks, where one block must be unchanged. */
    const int probe = L->nrot > 4096 || f->nbits >= 36;
    if (build_index(&L->index5, L->codes, L->nrot, f->nbits, probe ? 3 : 6, probe) != 0) return -1;
    return 0;
}

int napa_tag36h11_code(int id, uint64_t *code) {
    return napa_family_code("tag36h11", id, code);
}

int napa_family_code(const char *family, int id, uint64_t *code) {
    const napa_family *f = find_family(family);
    if (f == NULL || code == NULL || id < 0 || id >= f->ncodes) return -1;
    *code = f->codes[id];
    return 0;
}

int napa_params_size(void) { return (int)sizeof(napa_params); }

int napa_family_count(void) { return NAPA_FAMILY_COUNT; }

const char *napa_family_name(int index) {
    return index >= 0 && index < NAPA_FAMILY_COUNT ? napa_families[index].name : NULL;
}

int napa_family_info(const char *family, napa_family_layout *info) {
    const napa_family *f = find_family(family);
    if (f == NULL || info == NULL) return -1;
    info->ncodes = f->ncodes, info->nbits = f->nbits, info->width = f->width, info->total_width = f->total_width;
    info->reversed = f->reversed, info->min_distance = f->min_distance;
    family_layout L;
    int8_t perm[64];
    if (init_layout(&L, f, perm) != 0) return -1;
    info->max_hamming = L.max_hamming < 3 ? L.max_hamming : 3;
    info->recommended_hamming = L.recommended_hamming;
    for (int k = 0; k < 64; k++) {
        info->x[k] = k < f->nbits ? f->x[k] : 0;
        info->y[k] = k < f->nbits ? f->y[k] : 0;
    }
    return 0;
}

/* ---------------------------------------------------------------- lifecycle */

napa_detector *napa_create(void) { return napa_create_family("tag36h11"); }

#ifdef NAPA_SSSE3_DISPATCH
/* The CPU features the dispatched functions need. clang-cl defines __clang__, but __builtin_cpu_supports needs clang's
 * builtins library, which clang-cl doesn't link, so under _MSC_VER CPUID is read directly. */
static void cpu_features(int *ssse3, int *popcnt) {
#ifdef _MSC_VER
    int info[4];
    __cpuid(info, 1);
    *ssse3 = (info[2] >> 9) & 1;   /* leaf 1, ECX bit 9 */
    *popcnt = (info[2] >> 23) & 1; /* leaf 1, ECX bit 23 */
#else
    __builtin_cpu_init();
    *ssse3 = __builtin_cpu_supports("ssse3") != 0;
    *popcnt = (__builtin_cpu_supports("popcnt") != 0) | ((__builtin_cpu_supports("popcnt") && __builtin_cpu_supports("bmi2")) ? 2 : 0);
#endif
}
#endif

napa_detector *napa_create_family(const char *family) {
    const napa_family *f = find_family(family);
    if (f == NULL) return NULL;
    napa_detector *det = (napa_detector *)calloc(1, sizeof(napa_detector));
    if (det != NULL) {
        if (load_family(&det->fam, f) != 0) {
            napa_destroy(det);
            return NULL;
        }
        det->threads = 1;
#ifdef NAPA_SSSE3_DISPATCH
        cpu_features(&det->ssse3, &det->popcnt);
#endif
    }
    return det;
}

static void band_free(napa_detector *det);
static void scratch_free(label_scratch *s);
/* Each worker owns its code stamps and replay arrays and borrows the immutable family tables. */
static void free_workers(napa_detector *det) {
    for (int w = 0; w < det->worker_count; w++) {
        free(det->workers[w].fam.stamp);
        free(det->workers[w].lens_candidates.entries);
        free(det->workers[w].lens_wholes.entries);
    }
    free(det->workers);
    det->workers = NULL, det->worker_count = 0;
}

/* n detectors for the pool's threads (see workers). Without them the threads still run, only without decoding ahead. */
static void make_workers(napa_detector *det, int n) {
    napa_detector *w = (napa_detector *)calloc((size_t)n, sizeof(napa_detector));
    if (w == NULL) return;
    det->workers = w;
    for (int i = 0; i < n; i++) {
        w[i].fam = det->fam;
        w[i].fam.stamp_now = 0;
        w[i].fam.stamp = (uint32_t *)calloc((size_t)det->fam.nrot, sizeof(uint32_t));
        if (w[i].fam.stamp == NULL) {
            free_workers(det);
            return;
        }
        det->worker_count = i + 1;
    }
}

/* The detector pool thread `worker` decodes on: det itself for the caller (0), else that thread's own. */
static napa_detector *thread_detector(napa_detector *det, int worker) {
    return worker == 0 ? det : &det->workers[worker - 1];
}

void napa_destroy(napa_detector *det) {
    if (det == NULL) {
        return;
    }
    free_workers(det);
    free(det->memo_order), free(det->cand_runs);
    free(det->spare.runs), free(det->spare.parent), free(det->spare.slot), free(det->spare.boxes), free(det->spare.level_bits);
    scratch_free(&det->spare.scratch);
    free(det->spare.cands), free(det->spare.memo), free(det->spare.memo_order), free(det->spare.cand_runs);
    free(det->dmemo), free(det->whole_index);
    pool_destroy(det->pool);
    free(det->rake_done);
    band_free(det);
    free(det->floor_hist);
    for (int i = 0; i < 32; i++) free(det->saved[i].tiles);
    free(det->level);
    free(det->failed);
    free(det->memo);
    free(det->lens_candidates.entries), free(det->lens_wholes.entries);
    free(det->regrow_stack);
    free(det->regrow_mark);
    free(det->tone_blur);
    free(det->blocked_candidates);
    free(det->blocked_codes);
    free(det->linear_frame);
    free(det->shrunk);
    free(det->soft);
    free(det->soft_candidates);
    free(det->recovery_fits);
    free_family(&det->fam);
    free(det->runs);
    free(det->parent);
    free(det->boxes);
    free(det->slot);
    free(det->cands);
    free(det->diag);
    free(det->neck);
    free(det->neck_root);
    free(det->pieces);
    free(det->piece_root);
    free(det->piece_cand);
    free(det->piece_next);
    free(det->piece_out);
    free(det->shape_out);
    free(det->shape_centers);
    free(det->fine_wholes);
    free(det->out_centers);
    free(det->piece_centers);
    free(det->fates);
    free(det->first_fits.entries), free(det->first_fits.slots);
    free(det->level_bits);
    scratch_free(&det->scratch);
    free(det->contour_tiles);
    free(det->floors);
    free(det->box_rows);
    free(det);
}

/* Half-tile scratch rows: eight of minima and eight of maxima (a ring over half rows) and two of thresholds. */
enum { TILE = 4, HALF_ROWS = 18 };
/* Grows s for level rows of up to `row` samples and up to `tiles` tiles. */
static int scratch_reserve(label_scratch *s, size_t row, size_t tiles) {
    if (row > s->row_capacity) {
        /* Row buffers run 128 bytes past the row: whole tiles plus whole 64-sample mask words. Tile rows:
         * row / 4 + 1 tiles plus one padding tile at each end. */
        uint8_t **bytes[3] = {&s->row_min, &s->row_max, &s->row_thr}, **tile_rows[4] = {&s->nb_lo, &s->nb_hi, &s->nb_t, &s->nb_f};
        for (int k = 0; k < 3; k++) {
            uint8_t *p = (uint8_t *)realloc(*bytes[k], row + 128);
            if (p == NULL) return -1;
            *bytes[k] = p;
        }
        for (int k = 0; k < 4; k++) {
            uint8_t *p = (uint8_t *)realloc(*tile_rows[k], row / 4 + 32);
            if (p == NULL) return -1;
            *tile_rows[k] = p;
        }
        uint64_t *bits = (uint64_t *)realloc(s->row_bits, (row / 64 + 2) * sizeof(uint64_t));
        if (bits == NULL) return -1;
        s->row_bits = bits;
        /* Every edge of a row (row + 1 at most) plus decode_edges' eight spare entries. */
        uint16_t *edges = (uint16_t *)realloc(s->row_edges, (row + 16) * sizeof(uint16_t));
        if (edges == NULL) return -1;
        s->row_edges = edges;
        row_link *rank = (row_link *)realloc(s->pair_rank, 2 * (row / 2 + 2) * sizeof(row_link));
        if (rank == NULL) return -1;
        s->pair_rank = rank;
        uint8_t *half = (uint8_t *)realloc(s->half, HALF_ROWS * (row / 2 + 67));
        if (half == NULL) return -1;
        s->half = half;
        uint8_t *calm = (uint8_t *)realloc(s->calm, 8 * ((row + TILE - 1) / TILE + 1));
        if (calm == NULL) return -1;
        s->calm = calm;
        s->row_capacity = row;
    }
    if (tiles > s->tile_capacity) {
        uint8_t *p;
        if ((p = (uint8_t *)realloc(s->tile_min, tiles)) == NULL) return -1;
        s->tile_min = p;
        if ((p = (uint8_t *)realloc(s->tile_max, tiles)) == NULL) return -1;
        s->tile_max = p;
        s->tile_capacity = tiles;
    }
    return 0;
}

static void scratch_free(label_scratch *s) {
    free(s->row_min), free(s->row_max), free(s->row_thr);
    free(s->nb_lo), free(s->nb_hi), free(s->nb_t), free(s->nb_f);
    free(s->row_bits), free(s->row_edges), free(s->pair_rank);
    free(s->tile_min), free(s->tile_max);
    free(s->half);
    free(s->calm);
}

static int reserve_level_bits(napa_detector *det, size_t bit_words) {
    if (bit_words > det->level_bits_capacity) {
        uint64_t *p = (uint64_t *)realloc(det->level_bits, bit_words * sizeof(uint64_t));
        if (p == NULL) return -1;
        det->level_bits = p;
        det->level_bits_capacity = bit_words;
    }
    return 0;
}

static int ensure_buffers(napa_detector *det, size_t pixels, size_t tiles, size_t row, size_t max_runs) {
    /* pixels / row rows of at least (row + 63) / 64 + 1 words. */
    const size_t bit_words = (row ? pixels / row : 0) * (row / 64 + 2);
    if (reserve_level_bits(det, bit_words) != 0) return -1;
    if (max_runs > det->run_capacity) {
        void *p;
        if ((p = realloc(det->runs, max_runs * sizeof(napa_run))) == NULL) return -1;
        det->runs = (napa_run *)p;
        if ((p = realloc(det->parent, max_runs * sizeof(int32_t))) == NULL) return -1;
        det->parent = (int32_t *)p;
        if ((p = realloc(det->boxes, max_runs * sizeof(blob_box))) == NULL) return -1;
        det->boxes = (blob_box *)p;
        if ((p = realloc(det->slot, max_runs * sizeof(int32_t))) == NULL) return -1;
        det->slot = (int32_t *)p;
        det->run_capacity = max_runs;
    }
    const size_t window_tiles = 4 * ((row + TILE - 1) / TILE);
    if (scratch_reserve(&det->scratch, row, tiles < window_tiles ? tiles : window_tiles) != 0) return -1;
    if (pixels > det->level_capacity) {
        /* 64 spare bytes: the last row's SIMD compares read up to 63 samples past its end. */
        uint8_t *level = (uint8_t *)realloc(det->level, pixels + 64);
        if (level == NULL) return -1;
        det->level = level;
        det->level_capacity = pixels;
    }
    return 0;
}

/* ---------------------------------------------------------------- sampling */

/* The frame as the detector reads it. Reversed families read it inverted, one sample at a time, so the
 * frame is never copied. */
typedef struct image_view {
    const uint8_t *p;
    int w, h, stride, invert;
    const napa_lens *lens; /* NULL: fit straight sides in pixels */
} image_view;

static inline double sample_bilinear(const image_view *im, double x, double y) {
    const uint8_t *img = im->p;
    const int w = im->w, h = im->h, stride = im->stride;
    /* Negated compares also clamp NaN (from a degenerate homography) instead of reading out of bounds. */
    if (!(x >= 0)) x = 0;
    if (!(y >= 0)) y = 0;
    if (!(x <= w - 1.001)) x = w - 1.001;
    if (!(y <= h - 1.001)) y = h - 1.001;
    int x0 = (int)x;
    int y0 = (int)y;
    double fx = x - x0;
    double fy = y - y0;
    const uint8_t *p = img + (size_t)y0 * stride + x0;
    double a = p[0] + (p[1] - p[0]) * fx;
    double b = p[stride] + ((p + stride)[1] - p[stride]) * fx;
    double v = a + (b - a) * fy;
    return im->invert ? 255.0 - v : v;
}

#ifdef NAPA_SSE2
/* Lanes of a where mask is set, of b elsewhere. */
static inline __m128i sse2_select(__m128i mask, __m128i a, __m128i b) {
    return _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b));
}

typedef struct {
    const uint8_t *pa, *pb;
    __m128d fx, fy;
} sse2_bilinear_pair;

/* Separate clamping and address calculation from pixel loads so batched calls
 * overlap divisions and memory reads. Uses the scalar NaN-safe clamp order. */
static inline sse2_bilinear_pair prepare_bilinear_pair_sse2(const image_view *im, __m128d x, __m128d y) {
    const uint8_t *img = im->p;
    const int stride = im->stride;
    const __m128d zero = _mm_setzero_pd(), xmax = _mm_set1_pd(im->w - 1.001), ymax = _mm_set1_pd(im->h - 1.001);
    /* MAXPD selects its second operand for NaN, matching the scalar zero clamp. */
    x = _mm_min_pd(_mm_max_pd(x, zero), xmax);
    y = _mm_min_pd(_mm_max_pd(y, zero), ymax);
    __m128i xi = _mm_cvttpd_epi32(x), yi = _mm_cvttpd_epi32(y);
#if defined(__x86_64__) || defined(_M_X64)
    const uint64_t x64 = (uint64_t)_mm_cvtsi128_si64(xi), y64 = (uint64_t)_mm_cvtsi128_si64(yi);
    const uint8_t *pa = img + (size_t)(uint32_t)y64 * stride + (uint32_t)x64;
    const uint8_t *pb = img + (size_t)(uint32_t)(y64 >> 32) * stride + (uint32_t)(x64 >> 32);
#else
    const uint8_t *pa = img + (size_t)_mm_cvtsi128_si32(yi) * stride + _mm_cvtsi128_si32(xi);
    const uint8_t *pb = img + (size_t)_mm_cvtsi128_si32(_mm_srli_si128(yi, 4)) * stride +
                        _mm_cvtsi128_si32(_mm_srli_si128(xi, 4));
#endif
    sse2_bilinear_pair pair = {pa, pb, _mm_sub_pd(x, _mm_cvtepi32_pd(xi)), _mm_sub_pd(y, _mm_cvtepi32_pd(yi))};
    return pair;
}

static inline __m128d read_bilinear_pair_sse2(int stride, sse2_bilinear_pair pair) {
    uint16_t ta, tb, ba, bb;
    memcpy(&ta, pair.pa, 2), memcpy(&tb, pair.pb, 2);
    memcpy(&ba, pair.pa + stride, 2), memcpy(&bb, pair.pb + stride, 2);
#if defined(__x86_64__) || defined(_M_X64)
    const __m128i pixels = _mm_unpacklo_epi64(
        _mm_cvtsi64_si128((int64_t)((uint64_t)ta | ((uint64_t)tb << 32))),
        _mm_cvtsi64_si128((int64_t)((uint64_t)ba | ((uint64_t)bb << 32))));
#else
    const __m128i pixels = _mm_setr_epi32(ta, tb, ba, bb);
#endif
    const __m128i left = _mm_and_si128(pixels, _mm_set1_epi32(255));
    const __m128i delta = _mm_sub_epi32(_mm_srli_epi32(pixels, 8), left);
    __m128d p0 = _mm_cvtepi32_pd(left), p2 = _mm_cvtepi32_pd(_mm_srli_si128(left, 8));
    __m128d d01 = _mm_cvtepi32_pd(delta), d23 = _mm_cvtepi32_pd(_mm_srli_si128(delta, 8));
    __m128d a = _mm_add_pd(p0, _mm_mul_pd(d01, pair.fx)), b = _mm_add_pd(p2, _mm_mul_pd(d23, pair.fx));
    return _mm_add_pd(a, _mm_mul_pd(_mm_sub_pd(b, a), pair.fy));
}
#elif defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
/* Separating the clamp and address calculation lets projected samples finish their
 * divisions before the dependent pixel gathers. Each lane describes one sample. */
typedef struct {
    int64x2_t offset;
    float64x2_t fx, fy;
} bilinear_pair;

static inline bilinear_pair prepare_bilinear_pair(const image_view *im, float64x2_t x, float64x2_t y) {
    const float64x2_t zero = vdupq_n_f64(0), xmax = vdupq_n_f64(im->w - 1.001), ymax = vdupq_n_f64(im->h - 1.001);
#ifdef NAPA_LINUX_AARCH64
    x = vmaxnmq_f64(x, zero); /* numeric maximum also clamps NaNs to zero */
    y = vmaxnmq_f64(y, zero);
    x = vminq_f64(x, xmax);
    y = vminq_f64(y, ymax);
#else
    x = vbslq_f64(vcgeq_f64(x, zero), x, zero); /* !(x >= 0): 0 */
    y = vbslq_f64(vcgeq_f64(y, zero), y, zero);
    x = vbslq_f64(vcleq_f64(x, xmax), x, xmax); /* !(x <= w - 1.001): w - 1.001 */
    y = vbslq_f64(vcleq_f64(y, ymax), y, ymax);
#endif
    const int64x2_t xi = vcvtq_s64_f64(x), yi = vcvtq_s64_f64(y);
    /* Integer image dimensions bound each row index to 32 bits. The byte offset
     * can be larger, so multiply the row by the stride with a widening multiply. */
    bilinear_pair pair = {
        vmlal_n_s32(xi, vmovn_s64(yi), im->stride),
        vsubq_f64(x, vcvtq_f64_s64(xi)),
        vsubq_f64(y, vcvtq_f64_s64(yi))
    };
    return pair;
}

static inline float64x2_t read_bilinear_pair(const image_view *im, bilinear_pair pair) {
    const int stride = im->stride;
    const uint8_t *pa = im->p + vgetq_lane_s64(pair.offset, 0);
    const uint8_t *pb = im->p + vgetq_lane_s64(pair.offset, 1);
#if defined(NAPA_LINUX_AARCH64) && defined(__AARCH64EL__)
    uint16_t u0, u1, l0, l1;
    memcpy(&u0, pa, 2), memcpy(&u1, pb, 2);
    memcpy(&l0, pa + stride, 2), memcpy(&l1, pb + stride, 2);
    const int64x2_t top = {u0, u1}, bottom = {l0, l1};
    const int64x2_t low = vdupq_n_s64(255);
    const int64x2_t a0 = vandq_s64(top, low), a1 = vshrq_n_s64(top, 8);
    const int64x2_t b0 = vandq_s64(bottom, low), b1 = vshrq_n_s64(bottom, 8);
    const float64x2_t p0 = vcvtq_f64_s64(a0), d01 = vcvtq_f64_s64(vsubq_s64(a1, a0));
    const float64x2_t p2 = vcvtq_f64_s64(b0), d23 = vcvtq_f64_s64(vsubq_s64(b1, b0));
#else
    const float64x2_t p0 = {pa[0], pb[0]}, d01 = {pa[1] - pa[0], pb[1] - pb[0]};
    const float64x2_t p2 = {pa[stride], pb[stride]};
    const float64x2_t d23 = {(pa + stride)[1] - pa[stride], (pb + stride)[1] - pb[stride]};
#endif
    const float64x2_t a = vaddq_f64(p0, vmulq_f64(d01, pair.fx)), b = vaddq_f64(p2, vmulq_f64(d23, pair.fx));
    const float64x2_t val = vaddq_f64(a, vmulq_f64(vsubq_f64(b, a), pair.fy));
    return im->invert ? vsubq_f64(vdupq_n_f64(255.0), val) : val;
}

static inline float64x2_t sample_bilinear_pair(const image_view *im, float64x2_t x, float64x2_t y) {
    return read_bilinear_pair(im, prepare_bilinear_pair(im, x, y));
}
#endif

/* sample_bilinear at n pixel positions, two at a time where the CPU allows. */
static void sample_at(const image_view *im, const double *x, const double *y, int n, double *out) {
    int i = 0;
#ifdef NAPA_SSE2
    const int stride = im->stride, invert = im->invert;
    enum { SSE2_SAT_BATCH = 16 };
    while (n - i >= 2) {
        sse2_bilinear_pair samples[SSE2_SAT_BATCH];
        int pairs = (n - i) / 2;
        if (pairs > SSE2_SAT_BATCH) pairs = SSE2_SAT_BATCH;
        for (int j = 0; j < pairs; j++)
            samples[j] = prepare_bilinear_pair_sse2(im, _mm_loadu_pd(x + i + 2 * j), _mm_loadu_pd(y + i + 2 * j));
        if (!invert) {
            for (int j = 0; j < pairs; j++)
                _mm_storeu_pd(out + i + 2 * j, read_bilinear_pair_sse2(stride, samples[j]));
        } else {
            const __m128d c255 = _mm_set1_pd(255.0);
            for (int j = 0; j < pairs; j++)
                _mm_storeu_pd(out + i + 2 * j, _mm_sub_pd(c255, read_bilinear_pair_sse2(stride, samples[j])));
        }
        i += 2 * pairs;
    }
#elif defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
    for (; i + 2 <= n; i += 2) vst1q_f64(out + i, sample_bilinear_pair(im, vld1q_f64(x + i), vld1q_f64(y + i)));
#elif defined(NAPA_NO_SIMD) && (defined(__x86_64__) || defined(_M_X64))
    const uint8_t *img = im->p;
    const int stride = im->stride, invert = im->invert;
    const double xmax = im->w - 1.001, ymax = im->h - 1.001;
    enum { SC_SAT_BATCH = 16 };
    while (i < n) {
        int m = n - i;
        if (m > SC_SAT_BATCH) m = SC_SAT_BATCH;
        double fxs[SC_SAT_BATCH], fys[SC_SAT_BATCH];
        double p0[SC_SAT_BATCH], pd[SC_SAT_BATCH], q0[SC_SAT_BATCH], qd[SC_SAT_BATCH];
        const uint8_t *ptrs[SC_SAT_BATCH];
        for (int j = 0; j < m; j++) {
            double cx = x[i + j], cy = y[i + j];
            cx = cx >= 0 ? cx : 0;
            cy = cy >= 0 ? cy : 0;
            cx = cx <= xmax ? cx : xmax;
            cy = cy <= ymax ? cy : ymax;
            const int x0 = (int)cx, y0 = (int)cy;
            fxs[j] = cx - x0;
            fys[j] = cy - y0;
            ptrs[j] = img + (size_t)y0 * stride + x0;
        }
        for (int j = 0; j < m; j++) {
            uint16_t ta, ba;
            memcpy(&ta, ptrs[j], 2), memcpy(&ba, ptrs[j] + stride, 2);
            const int a0 = ta & 255, b0 = ba & 255;
            p0[j] = (double)a0, pd[j] = (double)((ta >> 8) - a0);
            q0[j] = (double)b0, qd[j] = (double)((ba >> 8) - b0);
        }
        if (!invert) {
            for (int j = 0; j < m; j++) {
                const double a = p0[j] + pd[j] * fxs[j], b = q0[j] + qd[j] * fxs[j];
                out[i + j] = a + (b - a) * fys[j];
            }
        } else {
            for (int j = 0; j < m; j++) {
                const double a = p0[j] + pd[j] * fxs[j], b = q0[j] + qd[j] * fxs[j];
                out[i + j] = 255.0 - (a + (b - a) * fys[j]);
            }
        }
        i += m;
    }
#endif
    for (; i < n; i++) out[i] = sample_bilinear(im, x[i], y[i]);
}

/* ---------------------------------------------------------------- threshold */

/* The finest level of a search that samples every other pixel also judges each sample against the 3x3 neighbourhood
 * of 2x2 half tiles around it, a 12 px window inside the tiles' 24 px one: nothing in the brightest NAPA_HALF_CAP
 * sixteenths of that small range is dark, whatever the wide window says. A tag's grey margin, or a pale quiet zone
 * beside a white wall, is then light beside the black border instead of joining it to the background. Where the small
 * neighbourhood is flat the wide threshold stands alone, so wide borders stay solid, and a threshold is only ever
 * lowered: dark samples are a subset of what the tiles alone would give. */
#define NAPA_HALF_CAP 6
/* The finest level, and the next unless that one is every pixel, only search neighbourhoods at least this many
 * times the minimum contrast. A tag's border against its quiet zone clears it easily; flat, noisy texture doesn't.
 * With every pixel sampled, tiny tags need the next level's weak signal to be searched at all. */
#define NAPA_FINEST_CONTRAST_NUM 12
#define NAPA_FINEST_CONTRAST_DEN 5
/* Cells below this sampling width retain the pre-crossing side estimate during refinement. */
#define NAPA_SMALL_CELL_PX 1.8
/* X-corners are refined only on tags whose edges curve at least this far from straight lines. */
#define NAPA_CURVED_TAG_MIN 0.3
/* Short edge runs beside a corner: most samples in a run, the least contrast worth trusting, how far an edge must
 * sit from the straight side to justify a fit, the smallest move worth keeping, and the bias worth acting on when
 * the sides disagreed about it. Beyond NAPA_LOCAL_MAX_BOW the border-width estimate of that bias stops holding. */
#define NAPA_LOCAL_EDGE_SAMPLES 32
#define NAPA_LOCAL_EDGE_CONTRAST 20.0
#define NAPA_LOCAL_EDGE_RADIUS 3.0
#define NAPA_LOCAL_EDGE_DISAGREE 0.2
#define NAPA_LOCAL_MIN_MOVE 0.2
#define NAPA_LOCAL_BIAS_MIN 0.25
#define NAPA_LOCAL_MAX_BOW 3.5
/* A camera gamma: the tag's rectangle in linear pixels reaches this far past its corners, far enough for every refinement read,
 * and is worth trying only if the tag's contrast there is at least this many times the contrast floor. */
#define NAPA_LINEAR_MARGIN_CELLS 2.5
#define NAPA_LINEAR_MARGIN_PIXELS 10
#define NAPA_LINEAR_MIN_CONTRAST 1.0
/* Each correction's decision fades across these widths instead of switching at its limit, so a tag near a limit moves part
 * of the way and noise can't flip it between two answers: the local refit's bias, side width ratio, bow, edge offset and
 * move; the whole-tag correction's side agreement, clipped bias and bias size. */
#define NAPA_FADE_BIAS 0.1
#define NAPA_FADE_WIDTH_RATIO 0.1
#define NAPA_FADE_BOW 0.1
#define NAPA_FADE_EDGE 0.1
#define NAPA_FADE_MOVE 0.1
#define NAPA_FADE_AGREEMENT 0.3
#define NAPA_FADE_CLIPPED_BIAS 0.015
#define NAPA_FADE_BIAS_STEP 0.05
/* The alternate side line: how fast outliers fade, as a share of the usual rejection distance, and how many passes. */
#define NAPA_SOFT_LINE_SCALE 0.7
#define NAPA_SOFT_LINE_PASSES 4
/* A real bow moves at least three corners. Fewer than three moving by this share of the largest shift, when that shift is
 * over this many cells, is one side's curve fit gone wrong on a straight tag. */
#define NAPA_BOW_MIN_SHARE 0.3
#define NAPA_BOW_LOPSIDED_CELLS 0.12
/* Motion blur widens some sides' edges and not others, which also makes the sides disagree about the border's width;
 * that disagreement says nothing about the tone curve, so a straight tag's refit stays out of it. */
#define NAPA_LOCAL_MAX_WIDTH_RATIO 1.3
/* Near the frame: the most edge samples per side, then what a shared radial lens must achieve to replace the fit: this
 * much bow, this much less residual than straight sides, and this close to four independent quadratics. */
#define NAPA_SIDE_SAMPLES 96
#define NAPA_LENS_MIN_KAPPA 0.02
#define NAPA_LENS_MIN_GAIN 0.3
#define NAPA_LENS_MAX_EXCESS 1.5
#define NAPA_LENS_MIN_SIDE_POINTS 6
/* Empirical noise gate for the extra radial parameter. The F-shaped score uses 48 rather than the asymptotic
 * white-noise reference of about 24 because neighbouring edge samples share blur and pixels. */
#define NAPA_LENS_MIN_F 48.0
/* The constants above are for a lens estimated from one tag's own bowed sides; those below, for the calibrated lens
 * given by napa_set_lens. With one, tags whose sides it bows less than this (pixels, at the middle) are fitted in
 * pixels. */
#define NAPA_LENS_STRAIGHT_PX 0.02
#define NAPA_LENS_STRAIGHT_COARSE_PX 0.25 /* the same for the coarse passes, which only have to converge */
#define NAPA_LENS_KNOT_PX 20.0 /* spacing of exact lens evaluations along a side */
/* The border and payload bias readings read the tag's cells through the lens only where it moves them at least this much
 * (pixels) from the plain grid. */
#define NAPA_LENS_BIAS_STRAIGHT_PX 0.05
#define NAPA_LENS_MEMO_NEAR_PX 1.0 /* corners that moved less keep a far-straighter-than-asked verdict */
/* Blur shifts a tag's apparent edges by an amount set by the tone curve. After decoding, the tag's own picture gives its
 * blur and tone, and these limits say when to trust that: smallest tag side in pixels, fit quality, how clearly curved
 * the tone must be, the least blur (in cells) on a side, and the edge width below which a tag is too sharp to bother. */
#define NAPA_TONE_MIN_SIDE 16.0
#define NAPA_TONE_MIN_FIT 0.94719
#define NAPA_TONE_MAX_CURVATURE (-0.1)
#define NAPA_TONE_SCREEN_CURVATURE 0.1
#define NAPA_TONE_MIN_BLUR 0.2
#define NAPA_TONE_MIN_EDGE_CELLS 0.7
#define NAPA_TONE_MAX_CELL 98.0
#define NAPA_TONE_SIGMAS 11
#define NAPA_TONE_START 4
/* Straight tones: the widest edge, in cells, worth a search past the screen, and the curvature range the straight model covers. */
#define NAPA_TONE_STRAIGHT_EDGE_CELLS 0.8
#define NAPA_TONE_STRAIGHT_MIN_CURVATURE 0.0
#define NAPA_TONE_STRAIGHT_MAX_CURVATURE 0.5
/* When a tag's picture is trusted enough to align to: how well its white ring fits, how well the whole picture fits, and how
 * blurred, or how unevenly blurred, it must be to need it. Then the gain in correlation that makes a move worthwhile. */
#define NAPA_ALIGN_MAX_RING_ERROR 0.35
#define NAPA_ALIGN_MIN_FIT 0.93
#define NAPA_ALIGN_MIN_BLUR 0.35
#define NAPA_ALIGN_MIN_ANISOTROPY 1.5
#define NAPA_ALIGN_MIN_GAIN 0.001
#define NAPA_ALIGN_ITERATIONS 2
/* Soft decoding, calibrated for tag36h11 only. A candidate must be this small and look this much like a tag before
 * its score is worth computing: mean side in pixels, tag white minus black, spread of its payload cells, how many of the
 * 28 border cells are dark, and how far the brightest border cell may rise past the midpoint. */
#define NAPA_SOFT_MIN_SIDE 8.172
#define NAPA_SOFT_MAX_SIDE 18.933
#define NAPA_SOFT_MIN_CONTRAST 50.0
#define NAPA_SOFT_MAX_CONTRAST 238.118
#define NAPA_SOFT_MIN_SPREAD 0.4338
#define NAPA_SOFT_MAX_SPREAD 1.2
#define NAPA_SOFT_MIN_DARK_BORDER 24
#define NAPA_SOFT_MAX_BORDER_Z 0.75
/* What the winning code must achieve: correlation with the whole tag, lead over the best different ID, separation of
 * the code's white and black payload cells, and lead over the non-tag patterns tags are most often confused with. */
#define NAPA_SOFT_MIN_NCC 0.900182
#define NAPA_SOFT_MIN_LEAD 0.626128
#define NAPA_SOFT_MIN_SEPARATION 0.606306
#define NAPA_SOFT_MIN_NONTAG_LEAD 0.058770
#define NAPA_SOFT_SAMPLES 30
#define NAPA_SOFT_AREA (NAPA_SOFT_SAMPLES * NAPA_SOFT_SAMPLES)
/* Blur bins, in steps of 0.02 cells: only those the side limits above can reach. */
#define NAPA_SOFT_FIRST_BIN 15
#define NAPA_SOFT_BINS 20
#define NAPA_SOFT_NONTAGS 8
#define NAPA_SOFT_IDS 587
#define NAPA_SOFT_CODES (4 * NAPA_SOFT_IDS)
/* A blocked payload: a code explains a failed read if every wrong cell lies in one rectangle of at most this many cells
 * whose samples are this flat, as a fraction of the tag's contrast. A random payload does that rarely, whatever the size. */
#define NAPA_BLOCKED_MAX_AREA 16
#define NAPA_BLOCKED_MAX_SPAN 0.2
#define NAPA_BLOCKED_MIN_WRONG 4
#define NAPA_BLOCKED_MAX_WRONG 16
/* Fit the payload cells freely: how much of their amplitude may contradict the winning code. */
#define NAPA_SOFT_FIT 38
#define NAPA_SOFT_MAX_DISAGREEMENT 0.0406
/* Tuning. A level keeps blobs whose bounding box spans up to NAPA_HI samples: a tag stays isolated
 * from its background only where its one-cell white margin spans about two samples (a side of 16+
 * samples), and its border stays solid under the tile threshold up to a side of about 64 samples,
 * which a rotated or tilted tag stretches to a box of about 96. Keep an overlapping band up to 192
 * so large low-contrast tags can be proposed before their thin quiet zone merges into the background.
 * Levels continue until the frame is under NAPA_LAST samples across. */
#define NAPA_HI 192
#define NAPA_LAST 144
/* Edges whose ramp is wider than this many cells overlap the next edge's ramp (motion or defocus
 * blur): locate them by midpoint crossing instead of the gradient's centre of mass. */
#define NAPA_CROSSING_CELLS 0.6
/* The final fit takes a profile every 1.5 px along each side, up to this many. */
#define NAPA_FINAL_POINTS 96
#define NAPA_SLENDER_ASPECT 4
/* The final fit leaves out each end of a side: half a search window (which follows the edge's width), at least 3 px
 * and 2% of the side, at most the coarse passes' 12%. Next to a corner the neighbouring side bends the profile. */
#define NAPA_SIDE_MARGIN 0.12
#define NAPA_SIDE_MIN_MARGIN 0.02
#define NAPA_SIDE_MARGIN_WINDOWS 0.5
#define NAPA_SIDE_MARGIN_PIXELS 3.0
/* An end joins the fit only where the border runs through it unbroken: edge strengths within this band of the middle
 * of the side's mean, and edges within this share of a cell (at least 0.5 px) of the line through the middle. */
#define NAPA_SIDE_END_MIN_STRENGTH 0.6
#define NAPA_SIDE_END_MAX_STRENGTH 1.67
#define NAPA_SIDE_END_REACH_CELLS 0.1
/* A corner refitted on its own is only trusted where the edges are sharp against a cell: under heavy blur the
 * corner's neighbourhood holds no separate edges to fit. */
#define NAPA_POLISH_MAX_EDGE_CELLS 0.6
/* Border cells whose width estimate is further than this share of a cell from the middle one are left out. */
#define NAPA_BORDER_CELL_REACH 0.07
#define NAPA_BORDER_CELLS_MAX 64
/* A balanced crossing is used on cells at least this wide, and only if it stays this close, in pixels, to the plain one. */
#define NAPA_BALANCE_MIN_CELL 2.4
#define NAPA_BALANCE_MAX_MOVE 0.12
/* Noise floors are measured per region on the current grid. Sparse grids cap the floor at
 * NAPA_FLOOR_CAP because texture can inflate the estimate. A noisy sparse grid re-rakes with
 * block averages, then re-measures. The dense grid keeps original pixels for tiny borders and
 * permits a higher floor; stride two supplies an averaged recovery pass for low-contrast tags. */
#define NAPA_REGION 64
#define NAPA_FLOOR_SIGMAS 6.0
#define NAPA_FLOOR_CAP 64
#define NAPA_NOISY_FLOOR 42
/* The cap after box averaging. Averaging already took most of the noise out, so a floor still above 64 there means
 * extreme noise (sigma above about 30 at stride two): capped at 64 it would let the noise form networks of dark blobs,
 * thousands of candidates a frame. The coarser levels reuse this level's floors, so the cap holds for them too: a tag in
 * such noise needs contrast well above it to be read (in a sweep, sigma 30 at contrast 60 read 7 of 12 tags, not 8).
 * It only applies where the differences are spread like noise (noise_spread): a dense board of small tags also has a
 * wide spread, from its cell edges, and keeps NAPA_FLOOR_CAP. */
#define NAPA_BOXED_FLOOR_CAP 128
#define NAPA_BOX_SIGMAS 7.0
/* Gaussian noise whose neighbouring-sample differences have median m leaves about NAPA_NEAR_EQUAL / m of them within
 * one level of zero: P(|d| < 1.5) = 3 / (sqrt(2 pi) sigma_d) for sigma_d = m / 0.6745, accurate to 1% at the medians
 * (m >= 8) that put a boxed floor above NAPA_FLOOR_CAP. Noise passes unless the near-equal count exceeds that by
 * NAPA_NOISE_EXCESS standard deviations of a Poisson count; flat cells and other flat areas give far more. */
#define NAPA_NEAR_EQUAL 0.807
#define NAPA_NOISE_EXCESS 6.0

/* Debug-only candidate trace (compile with -DNAPA_TRACE): one record per non-trivial blob with the
 * stage that rejected it, for attributing missed tags to a pipeline stage. Not thread-safe. */
#ifdef NAPA_TRACE
enum { TRACE_CAP = 1 << 16 };
static int napa_trace_buf[TRACE_CAP][6];
static int napa_trace_n;
NAPA_API int napa_trace_read(int *out, int max) {
    int n = napa_trace_n < max ? napa_trace_n : max;
    memcpy(out, napa_trace_buf, sizeof(int) * 6 * (size_t)n);
    napa_trace_n = 0;
    return n;
}
#define TRACE(stage)                                                                                         \
    do {                                                                                                     \
        if (napa_trace_n < TRACE_CAP) {                                                                      \
            int *r_ = napa_trace_buf[napa_trace_n++];                                                        \
            r_[0] = s, r_[1] = t_minx * s, r_[2] = t_miny * s, r_[3] = t_maxx * s, r_[4] = t_maxy * s,      \
            r_[5] = (stage);                                                                                 \
        }                                                                                                    \
    } while (0)
#else
#define TRACE(stage) ((void)0)
#endif

/* Debug-only stage timers (compile with -DNAPA_PROFILE): cumulative nanoseconds per stage. */
#ifdef NAPA_PROFILE
enum { PROF_RAKE, PROF_THRESHOLD, PROF_BLOBS, PROF_QUAD, PROF_FIT1, PROF_DECODE1, PROF_REFINE, PROF_DECODE2, PROF_N };
static uint64_t napa_prof[PROF_N + 1];
static uint64_t prof_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000u + (uint64_t)ts.tv_nsec;
}
NAPA_API int napa_profile_read(uint64_t *out, int max) {
    int n = PROF_N + 1 < max ? PROF_N + 1 : max;
    memcpy(out, napa_prof, sizeof(uint64_t) * (size_t)n);
    memset(napa_prof, 0, sizeof napa_prof);
    return n;
}
typedef struct { uint64_t previous; } pass_timer;
#define PROF_START (timer->previous = prof_now())
#define PROF_MARK(stage)                                                                                     \
    do {                                                                                                     \
        uint64_t prof_c_ = prof_now();                                                                                \
        napa_prof[stage] += prof_c_ - timer->previous;                                                               \
        timer->previous = prof_c_;                                                                                   \
    } while (0)
#else
typedef struct { int unused; } pass_timer;
#define PROF_START ((void)timer)
#define PROF_MARK(stage) ((void)timer)
#endif

#if defined(__GNUC__) || defined(__clang__)
#define napa_ctz64(x) __builtin_ctzll(x)
#define napa_clz64(x) __builtin_clzll(x)
#else
static int napa_ctz64(uint64_t x) {
    int n = 0;
    while (!(x & 1)) x >>= 1, n++;
    return n;
}
static int napa_clz64(uint64_t x) {
    int n = 0;
    while (!(x >> 63)) x <<= 1, n++;
    return n;
}
#endif

/* ---------------------------------------------------------------- rake */

#ifdef _MSC_VER
#define NAPA_RESTRICT __restrict
#else
#define NAPA_RESTRICT restrict
#endif

/* dst[x] = src[2x] for x < n. Coarser levels are every second sample of the level before. Not restrict:
 * building a level in place passes dst == src for the first row, which a forward pass reads before writing. */
static void gather2(uint8_t *dst, const uint8_t *src, int n) {
    int x = 0;
#ifdef NAPA_SSE2
    const __m128i even = _mm_set1_epi16(0x00ff);
    for (; x + 16 <= n; x += 16) {
        __m128i a = _mm_and_si128(_mm_loadu_si128((const __m128i *)(src + 2 * x)), even);
        __m128i b = _mm_and_si128(_mm_loadu_si128((const __m128i *)(src + 2 * x + 16)), even);
        _mm_storeu_si128((__m128i *)(dst + x), _mm_packus_epi16(a, b));
    }
#elif defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
    for (; x + 16 <= n; x += 16) vst1q_u8(dst + x, vld2q_u8(src + 2 * x).val[0]);
#endif
    for (; x < n; x++) dst[x] = src[2 * x];
}

#if defined(NAPA_LINUX_AARCH64) && defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
/* gather2 while streaming-prefetching a source row two steps ahead, one cache line per 32 output bytes. */
static void gather2_pf(uint8_t *NAPA_RESTRICT dst, const uint8_t *NAPA_RESTRICT src,
                       const uint8_t *ahead, int n) {
    int x = 0;
    for (; x + 32 <= n; x += 32) {
        __builtin_prefetch(ahead + 2 * x, 0, 0);
        const uint8_t *p = src + 2 * x;
        uint8x16_t a0 = vld1q_u8(p), a1 = vld1q_u8(p + 16);
        uint8x16_t b0 = vld1q_u8(p + 32), b1 = vld1q_u8(p + 48);
        vst1q_u8(dst + x, vuzp1q_u8(a0, a1));
        vst1q_u8(dst + x + 16, vuzp1q_u8(b0, b1));
    }
    for (; x + 16 <= n; x += 16) vst1q_u8(dst + x, vld2q_u8(src + 2 * x).val[0]);
    for (; x < n; x++) dst[x] = src[2 * x];
}
#endif

#ifdef NAPA_SSSE3_DISPATCH
__attribute__((target("ssse3"))) static int gather3_ssse3(uint8_t *dst, const uint8_t *src, int n) {
    /* Bytes 0, 3, ..., 45 of three 16-byte loads, each shuffled into its slice of the output. */
    const __m128i m0 = _mm_setr_epi8(0, 3, 6, 9, 12, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i m1 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 2, 5, 8, 11, 14, -1, -1, -1, -1, -1);
    const __m128i m2 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 1, 4, 7, 10, 13);
    int x = 0;
    for (; x + 16 <= n; x += 16) {
        const uint8_t *p = src + 3 * x;
        __m128i v = _mm_or_si128(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)p), m0),
                                 _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(p + 16)), m1));
        v = _mm_or_si128(v, _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(p + 32)), m2));
        _mm_storeu_si128((__m128i *)(dst + x), v);
    }
    return x;
}
#endif

/* dst[x] = src[s * x] for x < n, the rake along one image row. src must be readable to
 * src[s * (n - 1)] only, so vector paths stop a full vector before the end. */
static void gather_row(uint8_t *dst, const uint8_t *src, int n, int s, int ssse3) {
    int x = 0;
    if (s == 1) {
        memcpy(dst, src, (size_t)n);
        return;
    }
    if (s == 2) {
        int safe = n - 1; /* the SIMD loads read src[2x + 1] */
        gather2(dst, src, safe > 0 ? safe : 0);
        x = safe > 0 ? safe : 0;
    } else if (s == 3) {
#ifdef NAPA_SSSE3_DISPATCH
        if (ssse3 && n > 1) x = gather3_ssse3(dst, src, n - 1); /* the loads read up to src[3x + 47] */
#elif defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
        for (; x + 16 <= n - 1; x += 16) vst1q_u8(dst + x, vld3q_u8(src + 3 * x).val[0]);
#endif
    }
    (void)ssse3;
    for (; x < n; x++) dst[x] = src[(size_t)x * s];
}

/* Full-width source rows, including the last row, have exactly width valid bytes.
 * When the last stride-two sample has a following byte, use the full vectors. */
static inline void gather_image_row(uint8_t *dst, const uint8_t *src, int n, int s, int width, int ssse3) {
#if defined(NAPA_LINUX_AARCH64) || defined(NAPA_SSE2)
    if (s == 2 && n <= width / 2) {
        gather2(dst, src, n);
        return;
    }
#else
    (void)width;
#endif
    gather_row(dst, src, n, s, ssse3);
}

/* The sums of `count` adjacent blocks of `kernel` bytes (2, 4, 8 or 16), reading each byte once. */
static void block_sums(const uint8_t *row, uint16_t *sum, int count, int kernel) {
    int i = 0;
#ifdef NAPA_SSE2
    const __m128i zero = _mm_setzero_si128(), low = _mm_set1_epi16(0x00ff), one = _mm_set1_epi16(1);
    if (kernel == 2) {
        for (; i + 8 <= count; i += 8) {
            __m128i a = _mm_loadu_si128((const __m128i *)(row + 2 * i));
            _mm_storeu_si128((__m128i *)(sum + i), _mm_add_epi16(_mm_and_si128(a, low), _mm_srli_epi16(a, 8)));
        }
    } else if (kernel == 4) {
        for (; i + 8 <= count; i += 8) {
            __m128i a = _mm_loadu_si128((const __m128i *)(row + 4 * i)), b = _mm_loadu_si128((const __m128i *)(row + 4 * i + 16));
            a = _mm_madd_epi16(_mm_add_epi16(_mm_and_si128(a, low), _mm_srli_epi16(a, 8)), one);
            b = _mm_madd_epi16(_mm_add_epi16(_mm_and_si128(b, low), _mm_srli_epi16(b, 8)), one);
            _mm_storeu_si128((__m128i *)(sum + i), _mm_packs_epi32(a, b));
        }
    } else if (kernel == 8) {
        for (; i + 2 <= count; i += 2) {
            __m128i a = _mm_sad_epu8(_mm_loadu_si128((const __m128i *)(row + 8 * i)), zero);
            sum[i] = (uint16_t)_mm_cvtsi128_si32(a), sum[i + 1] = (uint16_t)_mm_extract_epi16(a, 4);
        }
    } else if (kernel == 16) {
        for (; i < count; i++) {
            __m128i a = _mm_sad_epu8(_mm_loadu_si128((const __m128i *)(row + 16 * i)), zero);
            sum[i] = (uint16_t)(_mm_cvtsi128_si32(a) + _mm_extract_epi16(a, 4));
        }
    }
#elif defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
    if (kernel == 2) {
        for (; i + 8 <= count; i += 8) vst1q_u16(sum + i, vpaddlq_u8(vld1q_u8(row + 2 * i)));
    } else {
        /* Each step halves the count from two bytes per sum: 16 x 2 bytes make 8 sums of 4, then 4 of 8, then 2 of 16. */
        int per = 32 / kernel;
        for (; i + per <= count; i += per) {
            uint16x8_t a = vpaddlq_u8(vld1q_u8(row + kernel * i)), b = vpaddlq_u8(vld1q_u8(row + kernel * i + 16));
            uint16x8_t fours = vcombine_u16(vpadd_u16(vget_low_u16(a), vget_high_u16(a)), vpadd_u16(vget_low_u16(b), vget_high_u16(b)));
            if (kernel == 4) {
                vst1q_u16(sum + i, fours);
                continue;
            }
            uint16x4_t eights = vpadd_u16(vget_low_u16(fours), vget_high_u16(fours));
            if (kernel == 8) {
                vst1_u16(sum + i, eights);
            } else {
                uint16x4_t sixteens = vpadd_u16(eights, eights);
                sum[i] = vget_lane_u16(sixteens, 0), sum[i + 1] = vget_lane_u16(sixteens, 1);
            }
        }
    }
#elif defined(NAPA_NO_SIMD) && (defined(__x86_64__) || defined(_M_X64))
    /* Little-endian words of eight bytes: add the byte pairs into 16-bit lanes, then fold
     * adjacent lanes. No lane can carry: a 16-byte sum is at most 4080. */
    const uint64_t bytes = UINT64_C(0x00ff00ff00ff00ff), halves = UINT64_C(0x0000ffff0000ffff);
    const int per = kernel <= 8 ? 8 / kernel : 1;
    for (; i + per <= count; i += per) {
        uint64_t x;
        memcpy(&x, row + kernel * i, sizeof x);
        uint64_t pairs = (x & bytes) + ((x >> 8) & bytes);
        if (kernel == 2) {
            memcpy(sum + i, &pairs, sizeof pairs);
            continue;
        }
        if (kernel == 16) {
            memcpy(&x, row + kernel * i + 8, sizeof x);
            pairs += (x & bytes) + ((x >> 8) & bytes);
        }
        if (kernel == 4) {
            const uint64_t fours = (pairs & halves) + ((pairs >> 16) & halves);
            sum[i] = (uint16_t)fours, sum[i + 1] = (uint16_t)(fours >> 32);
        } else {
            sum[i] = (uint16_t)((pairs * UINT64_C(0x0001000100010001)) >> 48);
        }
    }
#endif
    for (; i < count; i++) {
        unsigned total = 0;
        for (int k = 0; k < kernel; k++) total += row[kernel * i + k];
        sum[i] = (uint16_t)total;
    }
}

#if defined(NAPA_LINUX_AARCH64) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
/* Each two-by-two average is independent, so the rows need no shared scratch. */
static void box_rake2_rows(uint8_t *level, int lw, const uint8_t *img, int w, int h, int stride, int begin, int end) {
    const int whole = w / 2;
    for (int y = begin; y < end; y++) {
        const int yy = 2 * y;
        const uint8_t *a = img + (size_t)yy * stride;
        const uint8_t *b = yy + 1 < h ? a + stride : a;
        uint8_t *out = level + (size_t)y * lw;
        int x = 0;
        for (; x + 16 <= whole; x += 16) {
            const uint8_t *pa = a + x * 2, *pb = b + x * 2;
            const uint16x8_t lo = vpadalq_u8(vpaddlq_u8(vld1q_u8(pa)), vld1q_u8(pb));
            const uint16x8_t hi = vpadalq_u8(vpaddlq_u8(vld1q_u8(pa + 16)), vld1q_u8(pb + 16));
            vst1q_u8(out + x, vcombine_u8(vrshrn_n_u16(lo, 2), vrshrn_n_u16(hi, 2)));
        }
        for (; x < whole; x++)
            out[x] = (uint8_t)((a[2 * x] + a[2 * x + 1] + b[2 * x] + b[2 * x + 1] + 2) / 4);
        if (x < lw) out[x] = (uint8_t)((a[2 * x] + b[2 * x] + 1) / 2);
    }
}

enum { BOX_RAKE_ROWS = 64 };

typedef struct {
    uint8_t *level;
    const uint8_t *img;
    int lw, lh, w, h, stride;
} box_rake2_job;

static void box_rake2_part(void *arg, int k, int worker) {
    (void)worker;
    const box_rake2_job *job = (const box_rake2_job *)arg;
    const int begin = k * BOX_RAKE_ROWS;
    int end = begin + BOX_RAKE_ROWS;
    if (end > job->lh) end = job->lh;
    box_rake2_rows(job->level, job->lw, job->img, job->w, job->h, job->stride, begin, end);
}
#endif

/* The averaging rake: level[y][x] = mean of the s x s image block centred on (x * s, y * s), clipped
 * to the image. Each sample stands for its whole block, so sensor noise drops by a factor of s, and a
 * border cell's core still leaves every sample at least two thirds dark. Needs s <= 16 (16-bit sums)
 * and two scratch rows of w samples: acc (column sums) and hs (horizontal box sums).
 * The dense detector keeps stride-one proposals unfiltered for tiny tags, then uses a 3x3 kernel
 * at stride two to recover low-contrast tags. Edge fitting and decoding always read the original. */
static void box_rake(uint8_t *level, int lw, int lh, const uint8_t *img, int w, int h, int stride, int s, int kernel,
                     uint16_t *acc, uint16_t *hs) {
    int half = (kernel - 1) / 2;
    uint32_t count = (uint32_t)(kernel * kernel);
    /* ceil(2^32 / count): for n = sum + count/2 <= 65408, reciprocal error
     * is < n/2^32 < 1/count, so floor(n*m/2^32) equals floor(n/count). */
    uint64_t m = ((UINT64_C(1) << 32) + count - 1) / count;
    /* Blocks of a power-of-two width that tile the row are summed along the row first, which reads each pixel once. */
    int shift = 0;
    if (kernel == s && (s == 2 || s == 4 || s == 8 || s == 16)) shift = s == 2 ? 2 : s == 4 ? 4 : s == 8 ? 6 : 8;
    for (int y = 0; y < lh; y++) {
        int r0 = y * s - half, r1 = r0 + kernel;
        if (r0 < 0) r0 = 0;
        if (r1 > h) r1 = h;
        if (shift && r1 - r0 == kernel) {
            int x_lo = (half + s - 1) / s, x_hi = (w - kernel + half) / s + 1;
            if (x_hi > lw) x_hi = lw;
            int block_count = x_hi - x_lo;
            uint8_t *dst = level + (size_t)y * lw;
            if (block_count > 0) {
                const size_t first = (size_t)x_lo * s - half;
                block_sums(img + (size_t)r0 * stride + first, acc, block_count, kernel);
                for (int r = r0 + 1; r < r1; r++) {
                    block_sums(img + (size_t)r * stride + first, hs, block_count, kernel);
                    for (int i = 0; i < block_count; i++) acc[i] = (uint16_t)(acc[i] + hs[i]);
                }
                const uint16_t round = (uint16_t)(1u << (shift - 1));
                uint8_t *whole = dst + x_lo;
                for (int i = 0; i < block_count; i++) whole[i] = (uint8_t)((uint16_t)(acc[i] + round) >> shift);
                for (int x = 0; x < lw; x++) {
                    if (x == x_lo) x = x_hi;
                    if (x >= lw) break;
                    int c0 = x * s - half, c1 = c0 + kernel, sum = 0;
                    if (c0 < 0) c0 = 0;
                    if (c1 > w) c1 = w;
                    for (int r = r0; r < r1; r++) {
                        const uint8_t *p = img + (size_t)r * stride;
                        for (int c = c0; c < c1; c++) sum += p[c];
                    }
                    int cnt = (c1 - c0) * (r1 - r0);
                    dst[x] = (uint8_t)((sum + cnt / 2) / cnt);
                }
                continue;
            }
        }
        const uint8_t *row = img + (size_t)r0 * stride;
        for (int x = 0; x < w; x++) acc[x] = row[x];
        for (int r = r0 + 1; r < r1; r++) {
            row = img + (size_t)r * stride;
            for (int x = 0; x < w; x++) acc[x] = (uint16_t)(acc[x] + row[x]);
        }
        /* hs[c] = acc[c] + ... + acc[c + kernel - 1], for every block start c that fits in the row. */
        /* Built by doubling, so a kernel of k takes about log2(k) passes instead of k. */
        for (int c = 0; c < w; c++) hs[c] = acc[c];
        int span = 1;
        for (int bit = 3; bit >= 0; bit--) {
            if ((kernel >> (bit + 1)) == 0) continue; /* bits at or above the top one */
            int doubled = 2 * span;
            for (int c = 0; c + doubled <= w; c++) hs[c] = (uint16_t)(hs[c] + hs[c + span]);
            span = doubled;
            if ((kernel >> bit) & 1) {
                for (int c = 0; c + span < w; c++) hs[c] = (uint16_t)(hs[c] + acc[c + span]);
                span++;
            }
        }
        uint8_t *dst = level + (size_t)y * lw;
        /* Whole blocks are x_lo <= x < x_hi; the rest are clipped by the image edge. */
        int x_lo = (half + s - 1) / s, x_hi = (w - kernel + half) / s + 1;
        if (x_hi > lw) x_hi = lw;
        if (r1 - r0 < kernel) x_lo = x_hi = 0; /* a clipped row band: every block is partial */
        for (int x = x_lo; x < x_hi; x++) dst[x] = (uint8_t)(((hs[x * s - half] + count / 2) * m) >> 32);
        for (int x = 0; x < lw; x++) {
            if (x == x_lo && x_lo < x_hi) x = x_hi;
            if (x >= lw) break;
            int c0 = x * s - half, c1 = c0 + kernel, sum = 0;
            if (c0 < 0) c0 = 0;
            if (c1 > w) c1 = w;
            for (int c = c0; c < c1; c++) sum += acc[c];
            int cnt = (c1 - c0) * (r1 - r0);
            dst[x] = (uint8_t)((sum + cnt / 2) / cnt);
        }
    }
}

#if defined(NAPA_NO_SIMD) && (defined(__x86_64__) || defined(_M_X64))
/* Independent byte comparisons using scalar registers. Subtract the seven
 * low bits with a set guard bit in each lane, then resolve differing signs. */
static inline unsigned byte_lt_mask(uint64_t a, uint64_t b) {
    const uint64_t high = UINT64_C(0x8080808080808080);
    uint64_t ge_low = ((a & ~high) | high) - (b & ~high);
    uint64_t lt = ((~a & b) | (~(a ^ b) & ~ge_low)) & high;
    /* The high byte collects the eight comparison bits in sample order. */
    return (unsigned)(((lt >> 7) * UINT64_C(0x0102040810204080)) >> 56);
}
#endif

/* Bit x of bits[x / 64] is set where row[x] < thr[x], for x < lw; thr is zero (no sample is dark)
 * from lw up to the next multiple of 64, and both rows are readable that far. One compare and
 * movemask turn 16 samples into 16 bits (SSE2, which every x86-64 CPU has; NEON on ARM). */
static void dark_bits(const uint8_t *row, const uint8_t *thr, int lw, uint64_t *bits) {
    int words = (lw + 63) / 64;
    for (int w = 0; w < words; w++) {
        const uint8_t *r = row + 64 * w, *t = thr + 64 * w;
        uint64_t word = 0;
#ifdef NAPA_SSE2
        for (int k = 0; k < 4; k++) {
            __m128i a = _mm_loadu_si128((const __m128i *)(r + 16 * k));
            __m128i b = _mm_loadu_si128((const __m128i *)(t + 16 * k));
            __m128i ge = _mm_cmpeq_epi8(_mm_max_epu8(a, b), a); /* a >= b, unsigned */
            word |= (uint64_t)_mm_movemask_epi8(ge) << (16 * k);
        }
        word = ~word;
#elif defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD) && \
      defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        /* Fold all four comparisons together: each final byte holds eight consecutive bits.
         * Disjoint weights keep every pairwise sum exact in an unsigned byte. The lane-to-word
         * cast is little-endian; other NEON targets use the path below. */
        static const uint8_t weights[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
        const uint8x16_t wv = vld1q_u8(weights);
        uint8x16_t t0 = vld1q_u8(t), t1 = vld1q_u8(t + 16), t2 = vld1q_u8(t + 32), t3 = vld1q_u8(t + 48);
        if (!vmaxvq_u8(vorrq_u8(vorrq_u8(t0, t1), vorrq_u8(t2, t3)))) {
            bits[w] = 0;
            continue;
        }
        uint8x16_t a = vandq_u8(vcltq_u8(vld1q_u8(r), t0), wv);
        uint8x16_t b = vandq_u8(vcltq_u8(vld1q_u8(r + 16), t1), wv);
        uint8x16_t c = vandq_u8(vcltq_u8(vld1q_u8(r + 32), t2), wv);
        uint8x16_t d = vandq_u8(vcltq_u8(vld1q_u8(r + 48), t3), wv);
        uint8x16_t pairs = vpaddq_u8(vpaddq_u8(a, b), vpaddq_u8(c, d));
        uint8x16_t octets = vpaddq_u8(pairs, pairs);
        word = vget_lane_u64(vreinterpret_u64_u8(vget_low_u8(octets)), 0);
#elif defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
        static const uint8_t weights[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
        const uint8x16_t wv = vld1q_u8(weights);
        for (int k = 0; k < 4; k++) {
            uint8x16_t lt = vandq_u8(vcltq_u8(vld1q_u8(r + 16 * k), vld1q_u8(t + 16 * k)), wv);
            uint8x8_t sum = vpadd_u8(vget_low_u8(lt), vget_high_u8(lt));
            sum = vpadd_u8(sum, sum);
            sum = vpadd_u8(sum, sum); /* lane 0: bits of samples 0-7, lane 1: samples 8-15 */
            word |= (uint64_t)(vget_lane_u8(sum, 0) | (vget_lane_u8(sum, 1) << 8)) << (16 * k);
        }
#elif defined(NAPA_NO_SIMD) && defined(__x86_64__)
        for (int k = 0; k < 64; k += 8) {
            uint64_t pixels, thresholds;
            memcpy(&pixels, r + k, sizeof pixels);
            memcpy(&thresholds, t + k, sizeof thresholds);
            word |= (uint64_t)byte_lt_mask(pixels, thresholds) << k;
        }
#else
        for (int k = 0; k < 64; k++) word |= (uint64_t)(r[k] < t[k]) << k;
#endif
        bits[w] = word;
    }
}


/* Threshold two adjacent level rows against a single half-tile threshold row hthr (2 samples per hthr byte,
 * zero-padded by 32 bytes past (lw + 1) / 2), avoiding expanding hthr into trow and reading hthr once per pair. */
static void dark_bits_half_pair(const uint8_t *NAPA_RESTRICT r0, const uint8_t *NAPA_RESTRICT r1,
                                const uint8_t *NAPA_RESTRICT hthr, int lw,
                                uint64_t *NAPA_RESTRICT b0, uint64_t *NAPA_RESTRICT b1) {
    const int words = (lw + 63) / 64, full = lw / 64;
#if (defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD) && \
     defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__) || defined(NAPA_SSE2)
    const uint64_t tail_mask = (lw & 63) ? (((uint64_t)1 << (lw & 63)) - 1) : ~(uint64_t)0;
#endif
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD) && \
    defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    static const uint8_t weights[16] = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t wv = vld1q_u8(weights);
    for (int w = 0; w < words; w++) {
        const uint8_t *p0 = r0 + 64 * w, *p1 = r1 + 64 * w, *ht = hthr + 32 * w;
        uint8x16_t h0 = vld1q_u8(ht), h1 = vld1q_u8(ht + 16);
        if (!vmaxvq_u8(vorrq_u8(h0, h1))) {
            b0[w] = b1[w] = 0;
            continue;
        }
        uint8x16_t t0 = vzip1q_u8(h0, h0), t1 = vzip2q_u8(h0, h0);
        uint8x16_t t2 = vzip1q_u8(h1, h1), t3 = vzip2q_u8(h1, h1);
        uint8x16_t a0 = vandq_u8(vcltq_u8(vld1q_u8(p0), t0), wv);
        uint8x16_t a1 = vandq_u8(vcltq_u8(vld1q_u8(p0 + 16), t1), wv);
        uint8x16_t a2 = vandq_u8(vcltq_u8(vld1q_u8(p0 + 32), t2), wv);
        uint8x16_t a3 = vandq_u8(vcltq_u8(vld1q_u8(p0 + 48), t3), wv);
        uint8x16_t q0 = vpaddq_u8(vpaddq_u8(a0, a1), vpaddq_u8(a2, a3));
        uint64_t w0 = vget_lane_u64(vreinterpret_u64_u8(vget_low_u8(vpaddq_u8(q0, q0))), 0);
        uint8x16_t c0 = vandq_u8(vcltq_u8(vld1q_u8(p1), t0), wv);
        uint8x16_t c1 = vandq_u8(vcltq_u8(vld1q_u8(p1 + 16), t1), wv);
        uint8x16_t c2 = vandq_u8(vcltq_u8(vld1q_u8(p1 + 32), t2), wv);
        uint8x16_t c3 = vandq_u8(vcltq_u8(vld1q_u8(p1 + 48), t3), wv);
        uint8x16_t q1 = vpaddq_u8(vpaddq_u8(c0, c1), vpaddq_u8(c2, c3));
        uint64_t w1 = vget_lane_u64(vreinterpret_u64_u8(vget_low_u8(vpaddq_u8(q1, q1))), 0);
        if (w == full) w0 &= tail_mask, w1 &= tail_mask;
        b0[w] = w0;
        b1[w] = w1;
    }
#elif defined(NAPA_SSE2)
    for (int w = 0; w < words; w++) {
        const uint8_t *p0 = r0 + 64 * w, *p1 = r1 + 64 * w, *ht = hthr + 32 * w;
        __m128i h0 = _mm_loadu_si128((const __m128i *)ht);
        __m128i h1 = _mm_loadu_si128((const __m128i *)(ht + 16));
        if (_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_or_si128(h0, h1), _mm_setzero_si128())) == 0xffff) {
            b0[w] = b1[w] = 0;
            continue;
        }
        __m128i t[4] = {_mm_unpacklo_epi8(h0, h0), _mm_unpackhi_epi8(h0, h0),
                        _mm_unpacklo_epi8(h1, h1), _mm_unpackhi_epi8(h1, h1)};
        uint64_t w0 = 0, w1 = 0;
        for (int k = 0; k < 4; k++) {
            __m128i x0 = _mm_loadu_si128((const __m128i *)(p0 + 16 * k));
            __m128i x1 = _mm_loadu_si128((const __m128i *)(p1 + 16 * k));
            __m128i g0 = _mm_cmpeq_epi8(_mm_max_epu8(x0, t[k]), x0);
            __m128i g1 = _mm_cmpeq_epi8(_mm_max_epu8(x1, t[k]), x1);
            w0 |= (uint64_t)_mm_movemask_epi8(g0) << (16 * k);
            w1 |= (uint64_t)_mm_movemask_epi8(g1) << (16 * k);
        }
        w0 = ~w0, w1 = ~w1;
        if (w == full) w0 &= tail_mask, w1 &= tail_mask;
        b0[w] = w0;
        b1[w] = w1;
    }
#else
    for (int w = 0; w < words; w++) {
        const uint8_t *p0 = r0 + 64 * w, *p1 = r1 + 64 * w, *ht = hthr + 32 * w;
        uint64_t w0 = 0, w1 = 0;
        const int lim = w == full ? (lw & 63) : 64;
        int k = 0;
#if defined(NAPA_NO_SIMD) && (defined(__x86_64__) || defined(_M_X64))
        for (; k + 8 <= lim; k += 8) {
            uint32_t half;
            memcpy(&half, ht + k / 2, sizeof half);
            if (!half) continue;
            /* Duplicate each half-tile threshold into its two sample positions. */
            uint64_t t = ((uint64_t)half | (uint64_t)half << 16) & UINT64_C(0x0000ffff0000ffff);
            t = (t | t << 8) & UINT64_C(0x00ff00ff00ff00ff);
            t |= t << 8;
            uint64_t a, b;
            memcpy(&a, p0 + k, sizeof a);
            memcpy(&b, p1 + k, sizeof b);
            w0 |= (uint64_t)byte_lt_mask(a, t) << k;
            w1 |= (uint64_t)byte_lt_mask(b, t) << k;
        }
#endif
        for (; k < lim; k++) {
            const uint8_t tv = ht[k >> 1];
            w0 |= (uint64_t)(p0[k] < tv) << k;
            w1 |= (uint64_t)(p1[k] < tv) << k;
        }
        b0[w] = w0;
        b1[w] = w1;
    }
#endif
}

/* Append row y's runs of set bits as napa_runs. Run starts and ends are the set bits of
 * bits ^ (bits << 1), found with count-trailing-zeros, so the cost is per run, not per sample. */
static int extract_runs(const uint64_t *bits, int lw, int y, napa_run *R, int n) {
    int open = 0, x0 = 0;
    for (int w = 0; w * 64 < lw; w++) {
        uint64_t edges = bits[w] ^ ((bits[w] << 1) | (uint64_t)open);
        while (edges) {
            int b = napa_ctz64(edges);
            edges &= edges - 1;
            if (!open) {
                x0 = 64 * w + b, open = 1;
            } else {
                R[n].x0 = (uint16_t)x0, R[n].x1 = (uint16_t)(64 * w + b - 1), R[n].y = (uint16_t)y;
                n++, open = 0;
            }
        }
    }
    if (open) {
        R[n].x0 = (uint16_t)x0, R[n].x1 = (uint16_t)(lw - 1), R[n].y = (uint16_t)y;
        n++;
    }
    return n;
}

/* dst[4i..4i+3] = src[i] for i < n: each tile's threshold for its four sample columns. */
static void expand4(uint8_t *dst, const uint8_t *src, int n) {
    int i = 0;
#ifdef NAPA_SSE2
    for (; i + 16 <= n; i += 16) {
        __m128i v = _mm_loadu_si128((const __m128i *)(src + i));
        __m128i lo = _mm_unpacklo_epi8(v, v), hi = _mm_unpackhi_epi8(v, v);
        _mm_storeu_si128((__m128i *)(dst + 4 * i), _mm_unpacklo_epi16(lo, lo));
        _mm_storeu_si128((__m128i *)(dst + 4 * i + 16), _mm_unpackhi_epi16(lo, lo));
        _mm_storeu_si128((__m128i *)(dst + 4 * i + 32), _mm_unpacklo_epi16(hi, hi));
        _mm_storeu_si128((__m128i *)(dst + 4 * i + 48), _mm_unpackhi_epi16(hi, hi));
    }
#elif defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
    for (; i + 16 <= n; i += 16) {
        uint8x16_t v = vld1q_u8(src + i);
        uint8x16x2_t a = vzipq_u8(v, v);
        uint8x16x2_t b = vzipq_u8(a.val[0], a.val[0]), c = vzipq_u8(a.val[1], a.val[1]);
        vst1q_u8(dst + 4 * i, b.val[0]);
        vst1q_u8(dst + 4 * i + 16, b.val[1]);
        vst1q_u8(dst + 4 * i + 32, c.val[0]);
        vst1q_u8(dst + 4 * i + 48, c.val[1]);
    }
#endif
    for (; i < n; i++) memset(dst + 4 * i, src[i], 4);
}

/* dst[2i], dst[2i + 1] = src[i] for i < n: each half tile's value for its two sample columns. */
static void expand2(uint8_t *dst, const uint8_t *src, int n) {
    int i = 0;
#ifdef NAPA_SSE2
    for (; i + 16 <= n; i += 16) {
        __m128i v = _mm_loadu_si128((const __m128i *)(src + i));
        _mm_storeu_si128((__m128i *)(dst + 2 * i), _mm_unpacklo_epi8(v, v));
        _mm_storeu_si128((__m128i *)(dst + 2 * i + 16), _mm_unpackhi_epi8(v, v));
    }
#elif defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
    for (; i + 16 <= n; i += 16) {
        uint8x16_t v = vld1q_u8(src + i);
        uint8x16x2_t a = vzipq_u8(v, v);
        vst1q_u8(dst + 2 * i, a.val[0]);
        vst1q_u8(dst + 2 * i + 16, a.val[1]);
    }
#endif
    for (; i < n; i++) dst[2 * i] = dst[2 * i + 1] = src[i];
}

/* lo[t] = the least of a[2t], a[2t + 1], b[2t], b[2t + 1] and hi[t] = the greatest of the same four of c and d, for
 * t < (n + 1) / 2; an odd n's last pair is its last column alone. With two half rows' minima and maxima this gives
 * the 4x4 tiles' extrema (exactly tile_row_minmax's). */
static void pair_extrema(const uint8_t *a, const uint8_t *b, const uint8_t *c, const uint8_t *d, int n,
                         uint8_t *NAPA_RESTRICT lo, uint8_t *NAPA_RESTRICT hi) {
    int i = 0;
#ifdef NAPA_SSE2
    /* Each sample's min and max down the two rows, then across each 16-bit lane's two bytes, left in its low byte. */
    const __m128i low = _mm_set1_epi16(0x00ff);
    /* Overlap the first two vectors when a row ends between full blocks.
     * Both stores agree on the overlap; the scalar tail handles partial tiles. */
    const int remainder = n & 30;
    for (int next = remainder ? remainder : 32; i + 32 <= n; i = next, next += 32) {
        __m128i mn0 = _mm_min_epu8(_mm_loadu_si128((const __m128i *)(a + i)), _mm_loadu_si128((const __m128i *)(b + i)));
        __m128i mn1 = _mm_min_epu8(_mm_loadu_si128((const __m128i *)(a + i + 16)), _mm_loadu_si128((const __m128i *)(b + i + 16)));
        __m128i mx0 = _mm_max_epu8(_mm_loadu_si128((const __m128i *)(c + i)), _mm_loadu_si128((const __m128i *)(d + i)));
        __m128i mx1 = _mm_max_epu8(_mm_loadu_si128((const __m128i *)(c + i + 16)), _mm_loadu_si128((const __m128i *)(d + i + 16)));
        mn0 = _mm_min_epu8(mn0, _mm_srli_epi16(mn0, 8));
        mn1 = _mm_min_epu8(mn1, _mm_srli_epi16(mn1, 8));
        mx0 = _mm_and_si128(_mm_max_epu8(mx0, _mm_srli_epi16(mx0, 8)), low);
        mx1 = _mm_and_si128(_mm_max_epu8(mx1, _mm_srli_epi16(mx1, 8)), low);
        _mm_storeu_si128((__m128i *)(lo + i / 2), _mm_packus_epi16(mn0, mn1));
        _mm_storeu_si128((__m128i *)(hi + i / 2), _mm_packus_epi16(mx0, mx1));
    }
#elif defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
    for (; i + 32 <= n; i += 32) {
        vst1q_u8(lo + i / 2, vpminq_u8(vminq_u8(vld1q_u8(a + i), vld1q_u8(b + i)), vminq_u8(vld1q_u8(a + i + 16), vld1q_u8(b + i + 16))));
        vst1q_u8(hi + i / 2, vpmaxq_u8(vmaxq_u8(vld1q_u8(c + i), vld1q_u8(d + i)), vmaxq_u8(vld1q_u8(c + i + 16), vld1q_u8(d + i + 16))));
    }
#else
    /* Whole pairs without the edge clamp, which compilers vectorise; the loop below finishes an odd last column. */
    for (int t = 0; t < n / 2; t++) {
        const int k = 2 * t;
        uint8_t l = a[k] < b[k] ? a[k] : b[k], l1 = a[k + 1] < b[k + 1] ? a[k + 1] : b[k + 1];
        uint8_t h = c[k] > d[k] ? c[k] : d[k], h1 = c[k + 1] > d[k + 1] ? c[k + 1] : d[k + 1];
        lo[t] = l < l1 ? l : l1, hi[t] = h > h1 ? h : h1;
    }
    i = n & ~1;
#endif
    for (int t = i / 2; 2 * t < n; t++) {
        const int k = 2 * t, k1 = k + 1 < n ? k + 1 : k;
        uint8_t l = a[k] < b[k] ? a[k] : b[k], l1 = a[k1] < b[k1] ? a[k1] : b[k1];
        uint8_t h = c[k] > d[k] ? c[k] : d[k], h1 = c[k1] > d[k1] ? c[k1] : d[k1];
        lo[t] = l < l1 ? l : l1, hi[t] = h > h1 ? h : h1;
    }
}

/* One tile row's two half rows and its tile extrema together: reads the four level rows once,
 * writes both half rows' 2x2 extrema (hlo0/hhi0 and hlo1/hhi1), and reduces them in registers to
 * the 4x4 tile extrema (tmin/tmax), avoiding a second pass over the half-row buffers. */
static void tile_and_half_row_minmax(const uint8_t *L, int lw, int lh, int ty,
                                                   uint8_t *NAPA_RESTRICT hlo0, uint8_t *NAPA_RESTRICT hhi0,
                                                   uint8_t *NAPA_RESTRICT hlo1, uint8_t *NAPA_RESTRICT hhi1,
                                                   uint8_t *NAPA_RESTRICT tmin, uint8_t *NAPA_RESTRICT tmax) {
    const int y0 = ty * TILE;
    const uint8_t *a0 = L + (size_t)y0 * lw;
    const uint8_t *a1 = a0 + lw;
    const uint8_t *a2 = a1 + lw;
    const uint8_t *a3 = y0 + 3 < lh ? a2 + lw : a2;
    const int hw2 = (lw + 1) / 2;
    int i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
    for (; i + 32 <= lw; i += 32) {
        uint8x16_t r0a = vld1q_u8(a0 + i), r0b = vld1q_u8(a0 + i + 16);
        uint8x16_t r1a = vld1q_u8(a1 + i), r1b = vld1q_u8(a1 + i + 16);
        uint8x16_t lo0 = vpminq_u8(vminq_u8(r0a, r1a), vminq_u8(r0b, r1b));
        uint8x16_t hi0 = vpmaxq_u8(vmaxq_u8(r0a, r1a), vmaxq_u8(r0b, r1b));
        vst1q_u8(hlo0 + i / 2, lo0);
        vst1q_u8(hhi0 + i / 2, hi0);
        uint8x16_t r2a = vld1q_u8(a2 + i), r2b = vld1q_u8(a2 + i + 16);
        uint8x16_t r3a = vld1q_u8(a3 + i), r3b = vld1q_u8(a3 + i + 16);
        uint8x16_t lo1 = vpminq_u8(vminq_u8(r2a, r3a), vminq_u8(r2b, r3b));
        uint8x16_t hi1 = vpmaxq_u8(vmaxq_u8(r2a, r3a), vmaxq_u8(r2b, r3b));
        vst1q_u8(hlo1 + i / 2, lo1);
        vst1q_u8(hhi1 + i / 2, hi1);
        uint8x16_t lo01 = vminq_u8(lo0, lo1), hi01 = vmaxq_u8(hi0, hi1);
        vst1_u8(tmin + i / 4, vpmin_u8(vget_low_u8(lo01), vget_high_u8(lo01)));
        vst1_u8(tmax + i / 4, vpmax_u8(vget_low_u8(hi01), vget_high_u8(hi01)));
    }
    if (lw >= 32 && (lw & ~3) > i) {
        const int j = (lw & ~3) - 32;
        uint8x16_t r0a = vld1q_u8(a0 + j), r0b = vld1q_u8(a0 + j + 16);
        uint8x16_t r1a = vld1q_u8(a1 + j), r1b = vld1q_u8(a1 + j + 16);
        uint8x16_t lo0 = vpminq_u8(vminq_u8(r0a, r1a), vminq_u8(r0b, r1b));
        uint8x16_t hi0 = vpmaxq_u8(vmaxq_u8(r0a, r1a), vmaxq_u8(r0b, r1b));
        vst1q_u8(hlo0 + j / 2, lo0);
        vst1q_u8(hhi0 + j / 2, hi0);
        uint8x16_t r2a = vld1q_u8(a2 + j), r2b = vld1q_u8(a2 + j + 16);
        uint8x16_t r3a = vld1q_u8(a3 + j), r3b = vld1q_u8(a3 + j + 16);
        uint8x16_t lo1 = vpminq_u8(vminq_u8(r2a, r3a), vminq_u8(r2b, r3b));
        uint8x16_t hi1 = vpmaxq_u8(vmaxq_u8(r2a, r3a), vmaxq_u8(r2b, r3b));
        vst1q_u8(hlo1 + j / 2, lo1);
        vst1q_u8(hhi1 + j / 2, hi1);
        uint8x16_t lo01 = vminq_u8(lo0, lo1), hi01 = vmaxq_u8(hi0, hi1);
        vst1_u8(tmin + j / 4, vpmin_u8(vget_low_u8(lo01), vget_high_u8(lo01)));
        vst1_u8(tmax + j / 4, vpmax_u8(vget_low_u8(hi01), vget_high_u8(hi01)));
        i = lw & ~3;
    }
#elif defined(NAPA_SSE2)
    const __m128i low = _mm_set1_epi16(0x00ff);
    /* Overlap the first two vectors when a row ends between full blocks.
     * Both stores agree on the overlap; the scalar tail handles partial tiles. */
    const int remainder = lw & 28;
    for (int next = remainder ? remainder : 32; i + 32 <= lw; i = next, next += 32) {
        __m128i r0a = _mm_loadu_si128((const __m128i *)(a0 + i)), r0b = _mm_loadu_si128((const __m128i *)(a0 + i + 16));
        __m128i r1a = _mm_loadu_si128((const __m128i *)(a1 + i)), r1b = _mm_loadu_si128((const __m128i *)(a1 + i + 16));
        __m128i mn0a = _mm_min_epu8(r0a, r1a), mn0b = _mm_min_epu8(r0b, r1b);
        __m128i mx0a = _mm_max_epu8(r0a, r1a), mx0b = _mm_max_epu8(r0b, r1b);
        mn0a = _mm_min_epu8(mn0a, _mm_srli_epi16(mn0a, 8));
        mn0b = _mm_min_epu8(mn0b, _mm_srli_epi16(mn0b, 8));
        mx0a = _mm_and_si128(_mm_max_epu8(mx0a, _mm_srli_epi16(mx0a, 8)), low);
        mx0b = _mm_and_si128(_mm_max_epu8(mx0b, _mm_srli_epi16(mx0b, 8)), low);
        __m128i lo0 = _mm_packus_epi16(mn0a, mn0b), hi0 = _mm_packus_epi16(mx0a, mx0b);
        _mm_storeu_si128((__m128i *)(hlo0 + i / 2), lo0);
        _mm_storeu_si128((__m128i *)(hhi0 + i / 2), hi0);
        __m128i r2a = _mm_loadu_si128((const __m128i *)(a2 + i)), r2b = _mm_loadu_si128((const __m128i *)(a2 + i + 16));
        __m128i r3a = _mm_loadu_si128((const __m128i *)(a3 + i)), r3b = _mm_loadu_si128((const __m128i *)(a3 + i + 16));
        __m128i mn1a = _mm_min_epu8(r2a, r3a), mn1b = _mm_min_epu8(r2b, r3b);
        __m128i mx1a = _mm_max_epu8(r2a, r3a), mx1b = _mm_max_epu8(r2b, r3b);
        mn1a = _mm_min_epu8(mn1a, _mm_srli_epi16(mn1a, 8));
        mn1b = _mm_min_epu8(mn1b, _mm_srli_epi16(mn1b, 8));
        mx1a = _mm_and_si128(_mm_max_epu8(mx1a, _mm_srli_epi16(mx1a, 8)), low);
        mx1b = _mm_and_si128(_mm_max_epu8(mx1b, _mm_srli_epi16(mx1b, 8)), low);
        __m128i lo1 = _mm_packus_epi16(mn1a, mn1b), hi1 = _mm_packus_epi16(mx1a, mx1b);
        _mm_storeu_si128((__m128i *)(hlo1 + i / 2), lo1);
        _mm_storeu_si128((__m128i *)(hhi1 + i / 2), hi1);
        __m128i lo01 = _mm_min_epu8(lo0, lo1), hi01 = _mm_max_epu8(hi0, hi1);
        lo01 = _mm_min_epu8(lo01, _mm_srli_epi16(lo01, 8));
        hi01 = _mm_and_si128(_mm_max_epu8(hi01, _mm_srli_epi16(hi01, 8)), low);
        _mm_storel_epi64((__m128i *)(tmin + i / 4), _mm_packus_epi16(lo01, lo01));
        _mm_storel_epi64((__m128i *)(tmax + i / 4), _mm_packus_epi16(hi01, hi01));
    }
#else
    /* Without SIMD: whole sample pairs, then whole half-tile pairs, in loops without the edge clamp so that
     * compilers vectorise them; the loops below finish an odd last column. */
    for (int t = 0; t < lw / 2; t++) {
        const int k = 2 * t;
        uint8_t l0 = a0[k] < a1[k] ? a0[k] : a1[k], l01 = a0[k + 1] < a1[k + 1] ? a0[k + 1] : a1[k + 1];
        uint8_t h0 = a0[k] > a1[k] ? a0[k] : a1[k], h01 = a0[k + 1] > a1[k + 1] ? a0[k + 1] : a1[k + 1];
        hlo0[t] = l0 < l01 ? l0 : l01, hhi0[t] = h0 > h01 ? h0 : h01;
        uint8_t l1 = a2[k] < a3[k] ? a2[k] : a3[k], l11 = a2[k + 1] < a3[k + 1] ? a2[k + 1] : a3[k + 1];
        uint8_t h1 = a2[k] > a3[k] ? a2[k] : a3[k], h11 = a2[k + 1] > a3[k + 1] ? a2[k + 1] : a3[k + 1];
        hlo1[t] = l1 < l11 ? l1 : l11, hhi1[t] = h1 > h11 ? h1 : h11;
    }
    i = lw & ~1;
    for (int t = 0; t < i / 4; t++) {
        const int k = 2 * t;
        uint8_t l = hlo0[k] < hlo1[k] ? hlo0[k] : hlo1[k], l1 = hlo0[k + 1] < hlo1[k + 1] ? hlo0[k + 1] : hlo1[k + 1];
        uint8_t h = hhi0[k] > hhi1[k] ? hhi0[k] : hhi1[k], h1 = hhi0[k + 1] > hhi1[k + 1] ? hhi0[k + 1] : hhi1[k + 1];
        tmin[t] = l < l1 ? l : l1, tmax[t] = h > h1 ? h : h1;
    }
#endif
    for (int t = i / 2; 2 * t < lw; t++) {
        const int k = 2 * t, k1 = k + 1 < lw ? k + 1 : k;
        uint8_t l0 = a0[k] < a1[k] ? a0[k] : a1[k], l01 = a0[k1] < a1[k1] ? a0[k1] : a1[k1];
        uint8_t h0 = a0[k] > a1[k] ? a0[k] : a1[k], h01 = a0[k1] > a1[k1] ? a0[k1] : a1[k1];
        hlo0[t] = l0 < l01 ? l0 : l01, hhi0[t] = h0 > h01 ? h0 : h01;
        uint8_t l1 = a2[k] < a3[k] ? a2[k] : a3[k], l11 = a2[k1] < a3[k1] ? a2[k1] : a3[k1];
        uint8_t h1 = a2[k] > a3[k] ? a2[k] : a3[k], h11 = a2[k1] > a3[k1] ? a2[k1] : a3[k1];
        hlo1[t] = l1 < l11 ? l1 : l11, hhi1[t] = h1 > h11 ? h1 : h11;
    }
    for (int t = i / 4; 2 * t < hw2; t++) {
        const int k = 2 * t, k1 = k + 1 < hw2 ? k + 1 : k;
        uint8_t l = hlo0[k] < hlo1[k] ? hlo0[k] : hlo1[k], l1 = hlo0[k1] < hlo1[k1] ? hlo0[k1] : hlo1[k1];
        uint8_t h = hhi0[k] > hhi1[k] ? hhi0[k] : hhi1[k], h1 = hhi0[k1] > hhi1[k1] ? hhi0[k1] : hhi1[k1];
        tmin[t] = l < l1 ? l : l1, tmax[t] = h > h1 ? h : h1;
    }
}

/* Half row r of a level: the extrema of its 2x2 half tiles, over level rows 2r and 2r + 1 (an odd level's last row
 * alone). Loads each input row once for both min and max. */
static void half_row_minmax(const uint8_t *L, int lw, int lh, int r,
                            uint8_t *NAPA_RESTRICT lo, uint8_t *NAPA_RESTRICT hi) {
    const uint8_t *a = L + (size_t)(2 * r) * lw, *b = 2 * r + 1 < lh ? a + lw : a;
    int i = 0;
#ifdef NAPA_SSE2
    const __m128i low = _mm_set1_epi16(0x00ff);
    /* Overlap the first two vectors when a row ends between full blocks.
     * Both stores agree on the overlap; the scalar tail handles partial tiles. */
    const int remainder = lw & 30;
    for (int next = remainder ? remainder : 32; i + 32 <= lw; i = next, next += 32) {
        __m128i a0 = _mm_loadu_si128((const __m128i *)(a + i)), b0 = _mm_loadu_si128((const __m128i *)(b + i));
        __m128i a1 = _mm_loadu_si128((const __m128i *)(a + i + 16)), b1 = _mm_loadu_si128((const __m128i *)(b + i + 16));
        __m128i mn0 = _mm_min_epu8(a0, b0), mn1 = _mm_min_epu8(a1, b1);
        __m128i mx0 = _mm_max_epu8(a0, b0), mx1 = _mm_max_epu8(a1, b1);
        mn0 = _mm_min_epu8(mn0, _mm_srli_epi16(mn0, 8));
        mn1 = _mm_min_epu8(mn1, _mm_srli_epi16(mn1, 8));
        mx0 = _mm_and_si128(_mm_max_epu8(mx0, _mm_srli_epi16(mx0, 8)), low);
        mx1 = _mm_and_si128(_mm_max_epu8(mx1, _mm_srli_epi16(mx1, 8)), low);
        _mm_storeu_si128((__m128i *)(lo + i / 2), _mm_packus_epi16(mn0, mn1));
        _mm_storeu_si128((__m128i *)(hi + i / 2), _mm_packus_epi16(mx0, mx1));
    }
#elif defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
    for (; i + 32 <= lw; i += 32) {
        uint8x16_t a0 = vld1q_u8(a + i), b0 = vld1q_u8(b + i);
        uint8x16_t a1 = vld1q_u8(a + i + 16), b1 = vld1q_u8(b + i + 16);
        vst1q_u8(lo + i / 2, vpminq_u8(vminq_u8(a0, b0), vminq_u8(a1, b1)));
        vst1q_u8(hi + i / 2, vpmaxq_u8(vmaxq_u8(a0, b0), vmaxq_u8(a1, b1)));
    }
#else
    /* Whole pairs without the edge clamp, which compilers vectorise; the loop below finishes an odd last column. */
    for (int t = 0; t < lw / 2; t++) {
        const int k = 2 * t;
        uint8_t l = a[k] < b[k] ? a[k] : b[k], l1 = a[k + 1] < b[k + 1] ? a[k + 1] : b[k + 1];
        uint8_t h = a[k] > b[k] ? a[k] : b[k], h1 = a[k + 1] > b[k + 1] ? a[k + 1] : b[k + 1];
        lo[t] = l < l1 ? l : l1, hi[t] = h > h1 ? h : h1;
    }
    i = lw & ~1;
#endif
    for (int t = i / 2; 2 * t < lw; t++) {
        const int k = 2 * t, k1 = k + 1 < lw ? k + 1 : k;
        uint8_t l = a[k] < b[k] ? a[k] : b[k], l1 = a[k1] < b[k1] ? a[k1] : b[k1];
        uint8_t h = a[k] > b[k] ? a[k] : b[k], h1 = a[k1] > b[k1] ? a[k1] : b[k1];
        lo[t] = l < l1 ? l : l1, hi[t] = h > h1 ? h : h1;
    }
}

#if defined(__GNUC__) || defined(__clang__)
#define NAPA_FORCE_INLINE inline __attribute__((always_inline))
#define NAPA_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define NAPA_FORCE_INLINE __forceinline
#define NAPA_NOINLINE __declspec(noinline)
#else
#define NAPA_FORCE_INLINE inline
#define NAPA_NOINLINE
#endif

static inline int32_t find_root(int32_t *P, int32_t i) {
    while (P[i] != i) {
        P[i] = P[P[i]];
        i = P[i];
    }
    return i;
}

/* Join the components of runs a and b, linking the larger root under the smaller, so that a component's root
 * is always its earliest run, whatever order the joins come in. */
static NAPA_FORCE_INLINE void union_roots(int32_t *P, int32_t a, int32_t b) {
    const int32_t ra = find_root(P, a), rb = find_root(P, b);
    if (ra < rb) P[rb] = ra;
    else if (rb < ra) P[ra] = rb;
}

/* Require filled support beyond both corners before separating a diagonal contact.
 * A binary 2x2 saddle alone cannot distinguish a thin stroke from touching objects. */
static NAPA_FORCE_INLINE int filled_corner_contact(const uint8_t *L, int w, int h, int y, int x, int upper_left_dark, int floor) {
    if (x < 1 || x + 2 >= w || y < 2 || y + 1 >= h) return 0;
    int a = L[(size_t)(y - 1) * w + x], b = L[(size_t)(y - 1) * w + x + 1];
    int c = L[(size_t)y * w + x], d = L[(size_t)y * w + x + 1];
    int dark1 = upper_left_dark ? a : b, dark2 = upper_left_dark ? d : c;
    int white1 = upper_left_dark ? b : a, white2 = upper_left_dark ? c : d;
    int dark = dark1 > dark2 ? dark1 : dark2;
    int white = white1 < white2 ? white1 : white2;
    if (white - dark < floor) return 0;
    int limit = dark;
    int ax = upper_left_dark ? x : x + 1;
    int bx = upper_left_dark ? x + 1 : x;
    int da = upper_left_dark ? -1 : 1, db = -da;
    return L[(size_t)(y - 1) * w + ax + da] <= limit &&
           L[(size_t)(y - 2) * w + ax] <= limit &&
           L[(size_t)(y - 2) * w + ax + da] <= limit &&
           L[(size_t)y * w + bx + db] <= limit &&
           L[(size_t)(y + 1) * w + bx] <= limit &&
           L[(size_t)(y + 1) * w + bx + db] <= limit;
}

/* Labelling sees only this level's inputs and the buffers assigned to this pass. A band replaces
 * the three private buffers; its dark-bit rows remain disjoint parts of the shared level. */
static label_context label_context_for(napa_detector *det) {
    label_context ctx = {
        .level = det->level_view ? det->level_view : det->level,
        .borrowed = det->level_view != NULL,
        .floors = det->floors,
        .floor_cols = det->floor_cols, .floor_rows = det->floor_rows, .floor_uniform = det->floor_uniform,
        .level_contrast_min = det->level_contrast_min, .rescue_floor = det->rescue_floor, .rescue_delta = det->rescue_delta,
        .level_half = det->level_half, .limit_half_cap = det->limit_half_cap,
        .boxed_source = det->boxed_source, .quiet_budget = det->quiet_budget,
        .contour_tiles = det->contour_width ? det->contour_tiles : NULL,
        .level_extrema_in = det->level_extrema_in, .level_extrema_out = det->level_extrema_out,
        .runs = det->runs, .parent = det->parent, .scratch = &det->scratch, .level_bits = det->level_bits,
        .popcnt = det->popcnt
#ifdef NAPA_SSSE3_DISPATCH
        , .ssse3 = det->ssse3
#endif
    };
    return ctx;
}

/* Point at the owning fields so successful reallocations remain published even if a later one fails. */
static label_contacts label_contacts_for(napa_detector *det) {
    label_contacts contacts = {
        &det->diag, &det->neck, &det->neck_root,
        &det->diag_n, &det->neck_n, &det->diag_capacity, &det->neck_capacity
    };
    return contacts;
}

/* The corner rule at the diagonal between columns x and x + 1 of rows y - 1 and y, upper-left and
 * lower-right dark when left is set (else upper-right and lower-left), against the larger noise floor
 * of the regions around it. Both runs must already span two samples. */
static NAPA_FORCE_INLINE int corner_contact_at(const label_context *ctx, int lw, int lh, int factor, int x, int y,
                                               int left) {
    int floor = ctx->floors[0];
    if (!ctx->floor_uniform) {
        int cols = ctx->floor_cols, rows = ctx->floor_rows;
        int x0 = (x / TILE) * TILE * factor / NAPA_REGION;
        int x1 = ((x + 1) / TILE) * TILE * factor / NAPA_REGION;
        int y0 = ((y - 1) / TILE) * TILE * factor / NAPA_REGION;
        int y1 = (y / TILE) * TILE * factor / NAPA_REGION;
        if (x0 >= cols) x0 = cols - 1;
        if (x1 >= cols) x1 = cols - 1;
        if (y0 >= rows) y0 = rows - 1;
        if (y1 >= rows) y1 = rows - 1;
        const uint8_t *up = ctx->floors + (size_t)y0 * cols;
        const uint8_t *dn = ctx->floors + (size_t)y1 * cols;
        floor = up[x0] > up[x1] ? up[x0] : up[x1];
        if (dn[x0] > floor) floor = dn[x0];
        if (dn[x1] > floor) floor = dn[x1];
    }
    if (ctx->rescue_floor && floor > ctx->rescue_floor) floor = ctx->rescue_floor;
    return filled_corner_contact(ctx->level, lw, lh, y, x, left, floor);
}

/* Both paths must omit the same edges, including across regional noise-floor boundaries. Run a lies in
 * the row above run b, and they touch only diagonally. */
static NAPA_NOINLINE int separate_corner_contact(const label_context *ctx, int lw, int lh, int factor, int a, int b) {
    const napa_run *R = ctx->runs;
    if (R[a].x1 <= R[a].x0 || R[b].x1 <= R[b].x0) return 0;
    int left = R[a].x1 + 1 == R[b].x0;
    return corner_contact_at(ctx, lw, lh, factor, left ? R[b].x0 - 1 : R[b].x1, R[b].y, left);
}

static NAPA_FORCE_INLINE int bit_at(const uint64_t *bits, int x) { return (int)(bits[x >> 6] >> (x & 63)) & 1; }

/* separate_corner_contact for dark bit rows: upper and lower (row y) touch only diagonally between
 * columns x and x + 1, upper dark at x when left is set. The run ending at x and the run starting at
 * x + 1 must each span two samples. */
static NAPA_NOINLINE int separate_bit_contact(const label_context *ctx, int lw, int lh, int factor,
                                              const uint64_t *upper, const uint64_t *lower, int x, int y, int left) {
    const uint64_t *ends = left ? upper : lower, *starts = left ? lower : upper;
    if (x < 1 || x + 2 >= lw || !bit_at(ends, x - 1) || !bit_at(starts, x + 2)) return 0;
    return corner_contact_at(ctx, lw, lh, factor, x, y, left);
}

/* Join adjacent rows for optional splitting. Supported filled-corner contacts stay separate, as in
 * ordinary indexing. Other corner contacts (and, with split 2, one-sample necks) are deferred as pairs. */
static NAPA_FORCE_INLINE void join_rows(const label_context *ctx, const label_contacts *contacts, const napa_run *R,
                                        int32_t *P, int a, int a_end, int b, int b_end, const int split,
                                        int lw, int lh, int factor, int shadow) {
    while (a < a_end && b < b_end) {
        if (R[a].x1 + 1 < R[b].x0) {
            a++;
        } else if (R[b].x1 + 1 < R[a].x0) {
            b++;
        } else if (split && !shadow && (R[a].x1 + 1 == R[b].x0 || R[b].x1 + 1 == R[a].x0) &&
                   separate_corner_contact(ctx, lw, lh, factor, a, b)) {
            /* These contacts also stay separate in ordinary detection: do not defer them. */
            if (R[a].x1 < R[b].x1) a++;
            else b++;
        } else if (split == 2 ? (R[a].x1 < R[b].x1 ? R[a].x1 : R[b].x1) <= (R[a].x0 > R[b].x0 ? R[a].x0 : R[b].x0)
                              : split && (R[a].x1 + 1 == R[b].x0 || R[b].x1 + 1 == R[a].x0)) {
            /* A corner contact (no overlap) or, with split 2, a neck (one sample). */
            int corner = R[a].x1 + 1 == R[b].x0 || R[b].x1 + 1 == R[a].x0;
            int32_t *pairs = corner ? *contacts->diag : *contacts->neck;
            size_t *count = corner ? contacts->diag_n : contacts->neck_n;
            pairs[(*count)++] = a;
            pairs[(*count)++] = b;
            if (R[a].x1 < R[b].x1) a++;
            else b++;
        } else {
            /* A run of this row that touches nothing yet is a singleton (runs of one row
             * join only through the row above): hang it under a's parent, which still
             * precedes it. Runs whose parents match are already joined. */
            if (P[b] == b) P[b] = P[a];
            else if (P[b] != P[a]) union_roots(P, a, b);
            if (R[a].x1 < R[b].x1) a++;
            else b++;
        }
    }
}

/* Exact 4x4 tile extrema, with short bands and the final partial tile repeated at their edges. */
static void tile_row_minmax(const uint8_t *L, size_t lstride, int lw, int lh, int ty, int tw, uint8_t *vmin,
                            uint8_t *vmax, uint8_t *tmin, uint8_t *tmax) {
    int y0 = ty * TILE;
    int y1 = y0 + TILE < lh ? y0 + TILE : lh;
    int x = 0;
#ifdef NAPA_SSE2
    /* Whole 64-sample blocks in one pass: each sample's min and max over the band's rows (a short
     * band repeats its first row), then each tile's four within its 32-bit lane: two shift-and-min
     * steps leave the tile's value in the lane's low byte, and packing those gives 16 tiles. */
    const uint8_t *row[TILE];
    for (int k = 0; k < TILE; k++) row[k] = L + (size_t)(y0 + (y0 + k < y1 ? k : 0)) * lstride;
    const __m128i low = _mm_set1_epi32(0xff);
    /* Overlap the first two vectors when a row ends between full blocks.
     * Both stores agree on the overlap; the scalar tail handles partial tiles. */
    const int remainder = lw & 60;
    for (int next = remainder ? remainder : 64; x + 64 <= lw; x = next, next += 64) {
        __m128i lo[4], hi[4];
        for (int c = 0; c < 4; c++) {
            const int at = x + 16 * c;
            __m128i a = _mm_loadu_si128((const __m128i *)(row[0] + at)), b = _mm_loadu_si128((const __m128i *)(row[1] + at));
            __m128i d = _mm_loadu_si128((const __m128i *)(row[2] + at)), e = _mm_loadu_si128((const __m128i *)(row[3] + at));
            __m128i mn = _mm_min_epu8(_mm_min_epu8(a, b), _mm_min_epu8(d, e));
            __m128i mx = _mm_max_epu8(_mm_max_epu8(a, b), _mm_max_epu8(d, e));
            mn = _mm_min_epu8(mn, _mm_srli_epi32(mn, 8));
            mx = _mm_max_epu8(mx, _mm_srli_epi32(mx, 8));
            lo[c] = _mm_and_si128(_mm_min_epu8(mn, _mm_srli_epi32(mn, 16)), low);
            hi[c] = _mm_and_si128(_mm_max_epu8(mx, _mm_srli_epi32(mx, 16)), low);
        }
        _mm_storeu_si128((__m128i *)(tmin + x / 4),
                         _mm_packus_epi16(_mm_packs_epi32(lo[0], lo[1]), _mm_packs_epi32(lo[2], lo[3])));
        _mm_storeu_si128((__m128i *)(tmax + x / 4),
                         _mm_packus_epi16(_mm_packs_epi32(hi[0], hi[1]), _mm_packs_epi32(hi[2], hi[3])));
    }
    if (x >= lw) return;
#elif defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
    /* Whole 64-sample blocks: each sample's min and max over the band's rows (a short band repeats
     * its first row), then three pairwise min/max steps leave each 4-sample tile in one byte, in order. */
    const uint8_t *row[TILE];
    for (int k = 0; k < TILE; k++) row[k] = L + (size_t)(y0 + (y0 + k < y1 ? k : 0)) * lstride;
    for (; x + 64 <= lw; x += 64) {
        uint8x16_t mn[4], mx[4];
        for (int c = 0; c < 4; c++) {
            const int at = x + 16 * c;
            uint8x16_t a = vld1q_u8(row[0] + at), b = vld1q_u8(row[1] + at);
            uint8x16_t d = vld1q_u8(row[2] + at), e = vld1q_u8(row[3] + at);
            mn[c] = vminq_u8(vminq_u8(a, b), vminq_u8(d, e));
            mx[c] = vmaxq_u8(vmaxq_u8(a, b), vmaxq_u8(d, e));
        }
        vst1q_u8(tmin + x / 4, vpminq_u8(vpminq_u8(mn[0], mn[1]), vpminq_u8(mn[2], mn[3])));
        vst1q_u8(tmax + x / 4, vpmaxq_u8(vpmaxq_u8(mx[0], mx[1]), vpmaxq_u8(mx[2], mx[3])));
    }
    if (x >= lw) return;
#endif
    /* The rest of the row: a vertical pass over the band's rows (contiguous, so it vectorises), then
     * a short horizontal pass over its TILE-wide groups. */
    const int n = lw - x, tiles = tw - x / TILE;
    memcpy(vmin, L + (size_t)y0 * lstride + x, (size_t)n);
    memcpy(vmax, L + (size_t)y0 * lstride + x, (size_t)n);
    for (int y = y0 + 1; y < y1; y++) {
        const uint8_t *src = L + (size_t)y * lstride + x;
        for (int i = 0; i < n; i++) {
            uint8_t v = src[i];
            vmin[i] = v < vmin[i] ? v : vmin[i];
            vmax[i] = v > vmax[i] ? v : vmax[i];
        }
    }
    for (int i = n; i < TILE * tiles; i++) vmin[i] = vmin[n - 1], vmax[i] = vmax[n - 1];
    for (int t = 0; t < tiles; t++) {
        const uint8_t *a = vmin + 4 * t, *b = vmax + 4 * t;
        uint8_t l01 = a[0] < a[1] ? a[0] : a[1], l23 = a[2] < a[3] ? a[2] : a[3];
        uint8_t h01 = b[0] > b[1] ? b[0] : b[1], h23 = b[2] > b[3] ? b[2] : b[3];
        tmin[x / TILE + t] = l01 < l23 ? l01 : l23;
        tmax[x / TILE + t] = h01 > h23 ? h01 : h23;
    }
}

/* Independent output rows let the compiler vectorize the vertical 3x3 extrema pass. */
static void min3_max3(uint8_t *NAPA_RESTRICT lo, uint8_t *NAPA_RESTRICT hi, const uint8_t *a, const uint8_t *b,
                      const uint8_t *c, const uint8_t *d, const uint8_t *e, const uint8_t *f, int n) {
    for (int i = 0; i < n; i++) {
        uint8_t l = b[i], h = e[i];
        l = a[i] < l ? a[i] : l;
        l = c[i] < l ? c[i] : l;
        h = d[i] > h ? d[i] : h;
        h = f[i] > h ? f[i] : h;
        lo[i] = l;
        hi[i] = h;
    }
}

/* A population count for the labelling loops, which are compiled twice on x86: hw is a constant 1 in the copy
 * built for the POPCNT instruction (threshold_index_popcnt) and 0 elsewhere. */
#ifdef NAPA_SSSE3_DISPATCH
#define INDEX_POPCOUNT(hw, x) ((hw) ? __builtin_popcountll(x) : napa_popcount64(x))
#else
#define INDEX_POPCOUNT(hw, x) ((void)(hw), napa_popcount64(x))
#endif
/* Words of a row's edge index (index_edges): one per 64 samples, the word holding sample lw + 1, and a spare. */
enum { INDEX_WORDS = (NAPA_MAX_SIDE + 63) / 64 + 2 };

/* Edges of the runs of a | b: starts and the samples after ends, alternating. prefix counts them
 * through each word; word `words` is empty, for edges_before. */
static NAPA_FORCE_INLINE void index_edges(const uint64_t *a, const uint64_t *b, int words, uint64_t *mask,
                                          int32_t *prefix, const int hw) {
    uint64_t carry = 0;
    int count = 0;
    for (int w = 0; w < words; w++) {
        uint64_t x = a[w] | b[w], e = x ^ ((x << 1) | carry);
        carry = x >> 63;
        mask[w] = e;
        count += INDEX_POPCOUNT(hw, e);
        prefix[w] = count;
    }
    mask[words] = 0;
    prefix[words] = count;
}

/* Edges before q, for 0 <= q <= lw + 1. Halved and rounded down: runs ending before q - 1; rounded
 * up: runs starting before q. */
static NAPA_FORCE_INLINE int edges_before(const uint64_t *mask, const int32_t *prefix, int q, const int hw) {
    return prefix[q >> 6] - INDEX_POPCOUNT(hw, mask[q >> 6] >> (q & 63));
}

/* Label one complete run using the row's original ranks and union order.
 * Its complete record is already stored when contact checks inspect it.
 * Edges alternate start/end+1. Inclusive word counts minus the suffix from q give
 * counts before q, including at word and sentinel boundaries. Counts before b.x0
 * and b.x1+2 give the eight-connected range above; ordinary indexing then trims
 * supported corner contacts. Visit b and its neighbors in raster order so backward
 * roots retain the original packed order. Single-row runs need no row-pair mask. */
static NAPA_FORCE_INLINE void label_indexed_run(const label_context *ctx, int lw, int lh, int factor,
                                  int b, int prev_start, const uint64_t *mask, const int32_t *prefix, int shadow, int hw) {
    napa_run *R = ctx->runs;
    int32_t *P = ctx->parent;
    int f = prev_start + (edges_before(mask, prefix, R[b].x0, hw) >> 1);
    int g = prev_start + ((edges_before(mask, prefix, R[b].x1 + 2, hw) + 1) >> 1);
    if (!shadow && f < g) {
        if (R[f].x1 + 1 == R[b].x0 && separate_corner_contact(ctx, lw, lh, factor, f, b)) f++;
        if (f < g && R[g - 1].x0 == R[b].x1 + 1 && separate_corner_contact(ctx, lw, lh, factor, g - 1, b)) g--;
    }
    P[b] = f < g ? P[f] : b;
    for (int a = f + 1; a < g; a++)
        if (P[b] != P[a]) union_roots(P, a, b);
}

static NAPA_FORCE_INLINE int extract_labeled_runs(const label_context *ctx, const uint64_t *bits,
                                    int lw, int lh, int factor, int y, int n, int prev_start,
                                    const uint64_t *mask, const int32_t *prefix, const int shadow, int hw) {
    napa_run *R = ctx->runs;
    int open = 0, x0 = 0;
    for (int w = 0; w * 64 < lw; w++) {
        uint64_t edges = bits[w] ^ ((bits[w] << 1) | (uint64_t)open);
        while (edges) {
            int bit = napa_ctz64(edges);
            edges &= edges - 1;
            if (!open) {
                x0 = 64 * w + bit, open = 1;
            } else {
                R[n].x0 = (uint16_t)x0, R[n].x1 = (uint16_t)(64 * w + bit - 1), R[n].y = (uint16_t)y;
                label_indexed_run(ctx, lw, lh, factor, n, prev_start, mask, prefix, shadow, hw);
                n++, open = 0;
            }
        }
    }
    if (open) {
        R[n].x0 = (uint16_t)x0, R[n].x1 = (uint16_t)(lw - 1), R[n].y = (uint16_t)y;
        label_indexed_run(ctx, lw, lh, factor, n, prev_start, mask, prefix, shadow, hw);
        n++;
    }
    return n;
}

/* Row y's dark bits. Borrowed input need not have the owned level's 64 padding bytes: for narrow
 * images, rounded word loads can cross the array before the final row. */
static NAPA_FORCE_INLINE void level_row_bits(const label_context *ctx, const uint8_t *L, int lw, int lh, int y,
                                             const uint8_t *trow, uint64_t *bits) {
    if (ctx->borrowed && (size_t)(lh - y) * lw < ((size_t)lw + 63) / 64 * 64) {
        int whole = lw & ~63;
        uint8_t tail[64] = {0};
        memcpy(tail, L + (size_t)y * lw + whole, (size_t)(lw - whole));
        dark_bits(L + (size_t)y * lw, trow, whole, bits);
        dark_bits(tail, trow + whole, 64, bits + whole / 64);
    } else dark_bits(L + (size_t)y * lw, trow, lw, bits);
}

/* A lone dark box in sensor noise can join an intact rim to a distant
 * component through two diagonal contacts. Keep that bridge only if a
 * majority of its native samples actually fall below its threshold. */
static NAPA_NOINLINE void filter_boxed_bridges(const label_context *ctx, int lw, int lh, int y,
                                              const uint8_t *half_thr, uint64_t *bits) {
    const image_view *src = ctx->boxed_source;
    if (y == 0 || y + 1 >= lh || 2 * y + 1 >= src->h) return;
    const uint8_t *row = ctx->level + (size_t)y * lw;
    const uint8_t *native = src->p + (size_t)(2 * y) * src->stride;
    const int end = src->w / 2 < lw - 1 ? src->w / 2 : lw - 1;
    for (int w = 0; 64 * w < end; w++) {
        uint64_t dark = bits[w];
        /* Each horizontal pair uses one threshold. Two dark partners
         * are already connected and neither can be a diagonal bridge. */
        uint64_t pairs = dark & (dark >> 1) & UINT64_C(0x5555555555555555);
        for (uint64_t possible = dark & ~(pairs | (pairs << 1)); possible; possible &= possible - 1) {
            int x = 64 * w + napa_ctz64(possible);
            if (x == 0 || x >= end) continue;
            const int t = half_thr[x / 2];
            const uint8_t *p = row + x;
            if (p[-1] < t || p[1] < t || p[-lw] < t || p[lw] < t) continue;
            int diagonals = (p[-lw-1] < t) + (p[-lw+1] < t) + (p[lw-1] < t) + (p[lw+1] < t);
            if (diagonals < 2) continue;
            const uint8_t *a = native + 2 * x, *b = a + src->stride;
            if ((a[0] < t) + (a[1] < t) + (b[0] < t) + (b[1] < t) < 3)
                bits[w] &= ~(UINT64_C(1) << (x & 63));
        }
    }
}

static NAPA_FORCE_INLINE void level_pair_bits_half(const label_context *ctx, const uint8_t *L, int lw, int lh, int y,
                                                   int has_bottom, const uint8_t *hthr, uint64_t *top, int stride) {
    const int words = (lw + 63) / 64;
    if (has_bottom && (!ctx->borrowed || (size_t)(lh - (y + 1)) * lw >= (size_t)words * 64)) {
        dark_bits_half_pair(L + (size_t)y * lw, L + (size_t)(y + 1) * lw, hthr, lw, top, top + stride);
        top[words] = 0;
        top[stride + words] = 0;
        return;
    }
    uint8_t *trow = ctx->scratch->row_thr;
    const int tw = (lw + TILE - 1) / TILE, hw2 = (lw + 1) / 2;
    expand2(trow, hthr, hw2);
    memset(trow + lw, 0, (size_t)(4 * tw + 64 - lw));
    level_row_bits(ctx, L, lw, lh, y, trow, top);
    top[words] = 0;
    if (has_bottom) {
        level_row_bits(ctx, L, lw, lh, y + 1, trow, top + stride);
        top[stride + words] = 0;
    }
}

#ifdef NAPA_SSE2
/* SSE2 twins of NEON's vextq_u8(prev, cur, 15) (each lane's left neighbour) and vextq_u8(cur, next, 1) (its right
 * neighbour), and of vcgeq_u8. */
static inline __m128i sse2_left(__m128i prev, __m128i cur) {
    return _mm_or_si128(_mm_srli_si128(prev, 15), _mm_slli_si128(cur, 1));
}
static inline __m128i sse2_right(__m128i cur, __m128i next) {
    return _mm_or_si128(_mm_srli_si128(cur, 1), _mm_slli_si128(next, 15));
}
static inline __m128i sse2_ge_u8(__m128i a, __m128i b) { return _mm_cmpeq_epi8(_mm_max_epu8(a, b), a); }
/* A scalar column as the block before's lane 15, or the block after's lane 0. */
static inline __m128i sse2_before(uint8_t v) { return _mm_slli_si128(_mm_cvtsi32_si128(v), 15); }
static inline __m128i sse2_after(uint8_t v) { return _mm_cvtsi32_si128(v); }
/* Each lane's 3-wide horizontal minimum or maximum, lanes 15 of prev and 0 of next supplying the outer columns. */
static inline __m128i sse2_min3_h(__m128i prev, __m128i cur, __m128i next) {
    return _mm_min_epu8(_mm_min_epu8(sse2_left(prev, cur), cur), sse2_right(cur, next));
}
static inline __m128i sse2_max3_h(__m128i prev, __m128i cur, __m128i next) {
    return _mm_max_epu8(_mm_max_epu8(sse2_left(prev, cur), cur), sse2_right(cur, next));
}

/* One 16-tile block of tile_row_threshold_plain from its 3x3 extrema; floor is max(tile floor, contrast_min). */
static inline __m128i sse2_tile_threshold(__m128i l, __m128i h, __m128i floor) {
    return _mm_and_si128(sse2_ge_u8(_mm_sub_epi8(h, l), floor), _mm_avg_epu8(l, h));
}

/* The SSE2 twin of capped_half_threshold. At most three vectors by value for 32-bit MSVC. */
static inline __m128i sse2_half_threshold(__m128i lo, __m128i hi, __m128i floor,
                                          const __m128i *tile, int limit_half_cap) {
    const __m128i range = _mm_sub_epi8(hi, lo);
#if NAPA_HALF_CAP == 6
    const __m128i cap = _mm_avg_epu8(hi, _mm_avg_epu8(lo, _mm_avg_epu8(hi, lo)));
#else
    const __m128i zero = _mm_setzero_si128(), weight = _mm_set1_epi16(NAPA_HALF_CAP);
    const __m128i low = _mm_srli_epi16(_mm_mullo_epi16(_mm_unpacklo_epi8(range, zero), weight), 4);
    const __m128i high = _mm_srli_epi16(_mm_mullo_epi16(_mm_unpackhi_epi8(range, zero), weight), 4);
    const __m128i cap = _mm_sub_epi8(hi, _mm_packus_epi16(low, high));
#endif
    __m128i use_cap = sse2_ge_u8(range, floor);
    if (limit_half_cap) {
        const __m128i bright = _mm_avg_epu8(hi, _mm_avg_epu8(hi, _mm_avg_epu8(hi, lo)));
        use_cap = _mm_and_si128(use_cap, sse2_ge_u8(*tile, bright));
    }
    const __m128i no_cap = _mm_cmpeq_epi8(use_cap, _mm_setzero_si128());
    return _mm_min_epu8(*tile, _mm_or_si128(cap, no_cap));
}

/* Column extrema of rows a, b and c (minima) and d, e and f (maxima) at x. */
static inline void sse2_column_extrema(const uint8_t *a, const uint8_t *b, const uint8_t *c, const uint8_t *d,
                                       const uint8_t *e, const uint8_t *f, int x, __m128i *lo, __m128i *hi) {
    *lo = _mm_min_epu8(_mm_min_epu8(_mm_loadu_si128((const __m128i *)(a + x)), _mm_loadu_si128((const __m128i *)(b + x))),
                       _mm_loadu_si128((const __m128i *)(c + x)));
    *hi = _mm_max_epu8(_mm_max_epu8(_mm_loadu_si128((const __m128i *)(d + x)), _mm_loadu_si128((const __m128i *)(e + x))),
                       _mm_loadu_si128((const __m128i *)(f + x)));
}
#endif

#if !(defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)) && !defined(NAPA_SSE2)
/* Tiles per chunk of the portable threshold loops below (even, for half tiles). */
enum { THRESHOLD_CHUNK = 128 };

/* Column extrema of two half rows' 3x1 neighbourhoods, sharing the middle rows: l0/h0 over u, m0, m1 and l1/h1
 * over m0, m1, d. */
static void half_column_extrema(const uint8_t *NAPA_RESTRICT lu, const uint8_t *NAPA_RESTRICT lm0,
                                const uint8_t *NAPA_RESTRICT lm1, const uint8_t *NAPA_RESTRICT ld,
                                const uint8_t *NAPA_RESTRICT hu, const uint8_t *NAPA_RESTRICT hm0,
                                const uint8_t *NAPA_RESTRICT hm1, const uint8_t *NAPA_RESTRICT hd,
                                uint8_t *NAPA_RESTRICT l0, uint8_t *NAPA_RESTRICT h0, uint8_t *NAPA_RESTRICT l1,
                                uint8_t *NAPA_RESTRICT h1, int n) {
    for (int i = 0; i < n; i++) {
        const uint8_t ml = lm0[i] < lm1[i] ? lm0[i] : lm1[i], mh = hm0[i] > hm1[i] ? hm0[i] : hm1[i];
        l0[i] = lu[i] < ml ? lu[i] : ml, h0[i] = hu[i] > mh ? hu[i] : mh;
        l1[i] = ml < ld[i] ? ml : ld[i], h1[i] = mh > hd[i] ? mh : hd[i];
    }
}
#endif

/* Fused 3x3 tile thresholds for one tile row (ordinary non-shadow mode), reading the three tile extrema
 * rows directly with register-shifted horizontal neighbours (no nlo/nhi scratch round-trip). Writes
 * tt[0..tw-1] and returns (any != 0) | ((high_floor != 0) << 1). */
static NAPA_NOINLINE unsigned tile_row_threshold_plain(const uint8_t *NAPA_RESTRICT lo_u,
                                                       const uint8_t *NAPA_RESTRICT lo_m,
                                                       const uint8_t *NAPA_RESTRICT lo_d,
                                                       const uint8_t *NAPA_RESTRICT hi_u,
                                                       const uint8_t *NAPA_RESTRICT hi_m,
                                                       const uint8_t *NAPA_RESTRICT hi_d,
                                                       const uint8_t *NAPA_RESTRICT fl,
                                                       uint8_t *NAPA_RESTRICT tt, int tw,
                                                       uint8_t contrast_min, uint8_t rfloor) {
    int tx = 0;
    uint8_t any = 0, high_floor = 0;
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
    if (tw >= 16) {
        const uint8x16_t vcmin = vdupq_n_u8(contrast_min), vrf = vdupq_n_u8(rfloor);
        uint8x16_t vany = vdupq_n_u8(0), vhf = vdupq_n_u8(0);
        uint8x16_t cur_l = vminq_u8(vminq_u8(vld1q_u8(lo_u), vld1q_u8(lo_m)), vld1q_u8(lo_d));
        uint8x16_t cur_h = vmaxq_u8(vmaxq_u8(vld1q_u8(hi_u), vld1q_u8(hi_m)), vld1q_u8(hi_d));
        uint8x16_t prev_l = vdupq_n_u8(vgetq_lane_u8(cur_l, 0));
        uint8x16_t prev_h = vdupq_n_u8(vgetq_lane_u8(cur_h, 0));
        for (; tx + 16 <= tw; tx += 16) {
            uint8x16_t nxt_l, nxt_h;
            if (tx + 32 <= tw) {
                nxt_l = vminq_u8(vminq_u8(vld1q_u8(lo_u + tx + 16), vld1q_u8(lo_m + tx + 16)), vld1q_u8(lo_d + tx + 16));
                nxt_h = vmaxq_u8(vmaxq_u8(vld1q_u8(hi_u + tx + 16), vld1q_u8(hi_m + tx + 16)), vld1q_u8(hi_d + tx + 16));
            } else {
                const int c1 = tx + 16 < tw ? tx + 16 : tw - 1;
                uint8_t rl = lo_m[c1], rh = hi_m[c1];
                if (lo_u[c1] < rl) rl = lo_u[c1];
                if (lo_d[c1] < rl) rl = lo_d[c1];
                if (hi_u[c1] > rh) rh = hi_u[c1];
                if (hi_d[c1] > rh) rh = hi_d[c1];
                nxt_l = vdupq_n_u8(rl);
                nxt_h = vdupq_n_u8(rh);
            }
            uint8x16_t l = vminq_u8(vminq_u8(vextq_u8(prev_l, cur_l, 15), cur_l), vextq_u8(cur_l, nxt_l, 1));
            uint8x16_t h = vmaxq_u8(vmaxq_u8(vextq_u8(prev_h, cur_h, 15), cur_h), vextq_u8(cur_h, nxt_h, 1));
            uint8x16_t c = vsubq_u8(h, l);
            uint8x16_t fv = vld1q_u8(fl + tx);
            uint8x16_t ok = vandq_u8(vcgeq_u8(c, fv), vcgeq_u8(c, vcmin));
            uint8x16_t t = vandq_u8(ok, vrhaddq_u8(l, h));
            vst1q_u8(tt + tx, t);
            vany = vorrq_u8(vany, t);
            vhf = vorrq_u8(vhf, vcgtq_u8(fv, vrf));
            prev_l = cur_l, cur_l = nxt_l;
            prev_h = cur_h, cur_h = nxt_h;
        }
        if (tx < tw) {
            const int j = tw - 16, p = j - 1;
            uint8_t pl = lo_m[p], ph = hi_m[p];
            if (lo_u[p] < pl) pl = lo_u[p];
            if (lo_d[p] < pl) pl = lo_d[p];
            if (hi_u[p] > ph) ph = hi_u[p];
            if (hi_d[p] > ph) ph = hi_d[p];
            uint8x16_t cl = vminq_u8(vminq_u8(vld1q_u8(lo_u + j), vld1q_u8(lo_m + j)), vld1q_u8(lo_d + j));
            uint8x16_t ch = vmaxq_u8(vmaxq_u8(vld1q_u8(hi_u + j), vld1q_u8(hi_m + j)), vld1q_u8(hi_d + j));
            uint8x16_t nl = vdupq_n_u8(vgetq_lane_u8(cl, 15));
            uint8x16_t nh = vdupq_n_u8(vgetq_lane_u8(ch, 15));
            uint8x16_t l = vminq_u8(vminq_u8(vextq_u8(vdupq_n_u8(pl), cl, 15), cl), vextq_u8(cl, nl, 1));
            uint8x16_t h = vmaxq_u8(vmaxq_u8(vextq_u8(vdupq_n_u8(ph), ch, 15), ch), vextq_u8(ch, nh, 1));
            uint8x16_t c = vsubq_u8(h, l);
            uint8x16_t fv = vld1q_u8(fl + j);
            uint8x16_t ok = vandq_u8(vcgeq_u8(c, fv), vcgeq_u8(c, vcmin));
            uint8x16_t t = vandq_u8(ok, vrhaddq_u8(l, h));
            vst1q_u8(tt + j, t);
            vany = vorrq_u8(vany, t);
            vhf = vorrq_u8(vhf, vcgtq_u8(fv, vrf));
            tx = tw;
        }
        any = vmaxvq_u8(vany);
        high_floor = vmaxvq_u8(vhf);
    }
#elif defined(NAPA_SSE2)
    /* The NEON loop's twin: lane 15 of prev and lane 0 of next carry the neighbouring columns. */
    if (tw >= 16) {
        const __m128i vcmin = _mm_set1_epi8((char)contrast_min), vrf = _mm_set1_epi8((char)rfloor);
        const __m128i zero = _mm_setzero_si128();
        __m128i vany = zero, vhf = zero, cur_l, cur_h;
        sse2_column_extrema(lo_u, lo_m, lo_d, hi_u, hi_m, hi_d, 0, &cur_l, &cur_h);
        __m128i prev_l = _mm_slli_si128(cur_l, 15), prev_h = _mm_slli_si128(cur_h, 15);
        for (; tx + 16 <= tw; tx += 16) {
            __m128i nxt_l, nxt_h;
            if (tx + 32 <= tw) sse2_column_extrema(lo_u, lo_m, lo_d, hi_u, hi_m, hi_d, tx + 16, &nxt_l, &nxt_h);
            else {
                const int c1 = tx + 16 < tw ? tx + 16 : tw - 1;
                uint8_t rl = lo_m[c1], rh = hi_m[c1];
                if (lo_u[c1] < rl) rl = lo_u[c1];
                if (lo_d[c1] < rl) rl = lo_d[c1];
                if (hi_u[c1] > rh) rh = hi_u[c1];
                if (hi_d[c1] > rh) rh = hi_d[c1];
                nxt_l = sse2_after(rl);
                nxt_h = sse2_after(rh);
            }
            const __m128i fv = _mm_loadu_si128((const __m128i *)(fl + tx));
            const __m128i t = sse2_tile_threshold(sse2_min3_h(prev_l, cur_l, nxt_l), sse2_max3_h(prev_h, cur_h, nxt_h),
                                                  _mm_max_epu8(fv, vcmin));
            _mm_storeu_si128((__m128i *)(tt + tx), t);
            vany = _mm_or_si128(vany, t);
            vhf = _mm_or_si128(vhf, _mm_subs_epu8(fv, vrf)); /* nonzero where fv > rfloor */
            prev_l = cur_l, cur_l = nxt_l;
            prev_h = cur_h, cur_h = nxt_h;
        }
        if (tx < tw) {
            const int j = tw - 16, p = j - 1;
            uint8_t pl = lo_m[p], ph = hi_m[p];
            if (lo_u[p] < pl) pl = lo_u[p];
            if (lo_d[p] < pl) pl = lo_d[p];
            if (hi_u[p] > ph) ph = hi_u[p];
            if (hi_d[p] > ph) ph = hi_d[p];
            __m128i cl, ch;
            sse2_column_extrema(lo_u, lo_m, lo_d, hi_u, hi_m, hi_d, j, &cl, &ch);
            const __m128i fv = _mm_loadu_si128((const __m128i *)(fl + j));
            const __m128i t = sse2_tile_threshold(sse2_min3_h(sse2_before(pl), cl, _mm_srli_si128(cl, 15)),
                                                  sse2_max3_h(sse2_before(ph), ch, _mm_srli_si128(ch, 15)),
                                                  _mm_max_epu8(fv, vcmin));
            _mm_storeu_si128((__m128i *)(tt + j), t);
            vany = _mm_or_si128(vany, t);
            vhf = _mm_or_si128(vhf, _mm_subs_epu8(fv, vrf));
            tx = tw;
        }
        any = _mm_movemask_epi8(_mm_cmpeq_epi8(vany, zero)) != 0xffff;
        high_floor = _mm_movemask_epi8(_mm_cmpeq_epi8(vhf, zero)) != 0xffff;
    }
#else
    /* Without SIMD, the same neighbourhood separably, a chunk at a time: column extrema with the edge tiles
     * repeated, then branch-free horizontal three-taps, so compilers vectorise both loops. */
    uint8_t cl[THRESHOLD_CHUNK + 2], ch[THRESHOLD_CHUNK + 2];
    for (; tx < tw; tx += THRESHOLD_CHUNK) {
        const int n = tw - tx < THRESHOLD_CHUNK ? tw - tx : THRESHOLD_CHUNK;
        const int x0 = tx > 0 ? tx - 1 : 0, x2 = tx + n < tw ? tx + n : tw - 1;
        min3_max3(cl, ch, lo_u + x0, lo_m + x0, lo_d + x0, hi_u + x0, hi_m + x0, hi_d + x0, 1);
        min3_max3(cl + 1, ch + 1, lo_u + tx, lo_m + tx, lo_d + tx, hi_u + tx, hi_m + tx, hi_d + tx, n);
        min3_max3(cl + n + 1, ch + n + 1, lo_u + x2, lo_m + x2, lo_d + x2, hi_u + x2, hi_m + x2, hi_d + x2, 1);
        for (int i = 0; i < n; i++) {
            uint8_t l = cl[i + 1], h = ch[i + 1];
            l = cl[i] < l ? cl[i] : l;
            l = cl[i + 2] < l ? cl[i + 2] : l;
            h = ch[i] > h ? ch[i] : h;
            h = ch[i + 2] > h ? ch[i + 2] : h;
            uint8_t t = (uint8_t)(h - l) >= fl[tx + i] && (uint8_t)(h - l) >= contrast_min ? (uint8_t)((l + h + 1) >> 1) : 0;
            tt[tx + i] = t;
            any |= t;
            high_floor |= fl[tx + i] > rfloor;
        }
    }
#endif
    for (; tx < tw; tx++) { /* SIMD: rows of fewer than 16 tiles */
        const int x0 = tx > 0 ? tx - 1 : 0, x2 = tx + 1 < tw ? tx + 1 : tw - 1;
        uint8_t l = lo_m[tx], h = hi_m[tx];
        if (lo_u[tx] < l) l = lo_u[tx];
        if (lo_d[tx] < l) l = lo_d[tx];
        if (lo_u[x0] < l) l = lo_u[x0];
        if (lo_m[x0] < l) l = lo_m[x0];
        if (lo_d[x0] < l) l = lo_d[x0];
        if (lo_u[x2] < l) l = lo_u[x2];
        if (lo_m[x2] < l) l = lo_m[x2];
        if (lo_d[x2] < l) l = lo_d[x2];
        if (hi_u[tx] > h) h = hi_u[tx];
        if (hi_d[tx] > h) h = hi_d[tx];
        if (hi_u[x0] > h) h = hi_u[x0];
        if (hi_m[x0] > h) h = hi_m[x0];
        if (hi_d[x0] > h) h = hi_d[x0];
        if (hi_u[x2] > h) h = hi_u[x2];
        if (hi_m[x2] > h) h = hi_m[x2];
        if (hi_d[x2] > h) h = hi_d[x2];
        uint8_t t = (uint8_t)(h - l) >= fl[tx] && (uint8_t)(h - l) >= contrast_min ? (uint8_t)((l + h + 1) >> 1) : 0;
        tt[tx] = t;
        any |= t;
        high_floor |= fl[tx] > rfloor;
    }
    return (unsigned)(any != 0) | ((unsigned)(high_floor != 0) << 1);
}

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
static inline uint8x16_t capped_half_threshold(uint8x16_t lo, uint8x16_t hi, uint8x16_t tile,
                                               uint8x16_t floor, int limit_half_cap) {
    uint8x16_t range = vsubq_u8(hi, lo);
#if NAPA_HALF_CAP == 6
    /* hi - floor(6 * (hi - lo) / 16) = ceil((5 * hi + 3 * lo) / 8).
     * Nest the rounded half-additions entirely in byte lanes. */
    uint8x16_t cap = vrhaddq_u8(hi, vrhaddq_u8(lo, vrhaddq_u8(hi, lo)));
#else
    uint8x16_t weight = vdupq_n_u8(NAPA_HALF_CAP);
    uint8x8_t low = vshrn_n_u16(vmull_u8(vget_low_u8(range), vget_low_u8(weight)), 4);
    uint8x8_t high = vshrn_n_u16(vmull_high_u8(range, weight), 4);
    uint8x16_t cap = vsubq_u8(hi, vcombine_u8(low, high));
#endif
    uint8x16_t use_cap = vcgeq_u8(range, floor);
    if (limit_half_cap) {
        uint8x16_t bright = vrhaddq_u8(hi, vrhaddq_u8(hi, vrhaddq_u8(hi, lo)));
        use_cap = vandq_u8(use_cap, vcgeq_u8(tile, bright));
    }
    return vbslq_u8(use_cap, vminq_u8(tile, cap), tile);
}
#endif

/* Dense printed structure can put mixed edge pixels just below the large
 * tile's midpoint. Preserve these when the local window also sees paper
 * clearly above that midpoint. The 1/8 range tolerates near-grey endpoints,
 * where the original cap still keeps a grey margin light. The SIMD paths
 * implement hi - ((hi - lo) >> 3) with three rounded averages. */
static inline uint8_t half_threshold(uint8_t lo, uint8_t hi, uint8_t tile, uint8_t floor,
                                     uint8_t contrast_min, int limit_half_cap) {
    const int range = hi - lo;
    if (range < floor || range < contrast_min ||
        (limit_half_cap && hi - (range >> 3) > tile)) return tile;
    const uint8_t cap = (uint8_t)(hi - ((range * NAPA_HALF_CAP) >> 4));
    return cap < tile ? cap : tile;
}

/* Fused 3x3 half-tile threshold caps for both half rows of a tile row (when has_two != 0), reading
 * the four half-row extrema rows directly without a min3_max3 scratch buffer, sharing the two middle
 * rows' extrema and tt/fl loads across both outputs, and zero-padding 32 bytes past hw2. */
static NAPA_NOINLINE void half_rows_threshold(const uint8_t *NAPA_RESTRICT lu, const uint8_t *NAPA_RESTRICT lm0,
                                              const uint8_t *NAPA_RESTRICT lm1, const uint8_t *NAPA_RESTRICT ld,
                                              const uint8_t *NAPA_RESTRICT hu, const uint8_t *NAPA_RESTRICT hm0,
                                              const uint8_t *NAPA_RESTRICT hm1, const uint8_t *NAPA_RESTRICT hd,
                                              const uint8_t *NAPA_RESTRICT tt, const uint8_t *NAPA_RESTRICT fl,
                                              uint8_t *NAPA_RESTRICT out0, uint8_t *NAPA_RESTRICT out1,
                                              int hw2, int has_two, uint8_t contrast_min, int limit_half_cap) {
    int tx = 0;
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
    if (has_two && hw2 >= 16) {
        const uint8x16_t vcmin = vdupq_n_u8(contrast_min);
        uint8x16_t ml = vminq_u8(vld1q_u8(lm0), vld1q_u8(lm1));
        uint8x16_t mh = vmaxq_u8(vld1q_u8(hm0), vld1q_u8(hm1));
        uint8x16_t cur_l0 = vminq_u8(vld1q_u8(lu), ml), cur_l1 = vminq_u8(ml, vld1q_u8(ld));
        uint8x16_t cur_h0 = vmaxq_u8(vld1q_u8(hu), mh), cur_h1 = vmaxq_u8(mh, vld1q_u8(hd));
        uint8x16_t prev_l0 = vdupq_n_u8(vgetq_lane_u8(cur_l0, 0)), prev_l1 = vdupq_n_u8(vgetq_lane_u8(cur_l1, 0));
        uint8x16_t prev_h0 = vdupq_n_u8(vgetq_lane_u8(cur_h0, 0)), prev_h1 = vdupq_n_u8(vgetq_lane_u8(cur_h1, 0));
        for (; tx + 16 <= hw2; tx += 16) {
            uint8x16_t nxt_l0, nxt_l1, nxt_h0, nxt_h1;
            if (tx + 32 <= hw2) {
                uint8x16_t nml = vminq_u8(vld1q_u8(lm0 + tx + 16), vld1q_u8(lm1 + tx + 16));
                uint8x16_t nmh = vmaxq_u8(vld1q_u8(hm0 + tx + 16), vld1q_u8(hm1 + tx + 16));
                nxt_l0 = vminq_u8(vld1q_u8(lu + tx + 16), nml);
                nxt_l1 = vminq_u8(nml, vld1q_u8(ld + tx + 16));
                nxt_h0 = vmaxq_u8(vld1q_u8(hu + tx + 16), nmh);
                nxt_h1 = vmaxq_u8(nmh, vld1q_u8(hd + tx + 16));
            } else {
                const int c1 = tx + 16 < hw2 ? tx + 16 : hw2 - 1;
                const uint8_t nml = lm0[c1] < lm1[c1] ? lm0[c1] : lm1[c1];
                const uint8_t nmh = hm0[c1] > hm1[c1] ? hm0[c1] : hm1[c1];
                nxt_l0 = vdupq_n_u8(lu[c1] < nml ? lu[c1] : nml);
                nxt_l1 = vdupq_n_u8(nml < ld[c1] ? nml : ld[c1]);
                nxt_h0 = vdupq_n_u8(hu[c1] > nmh ? hu[c1] : nmh);
                nxt_h1 = vdupq_n_u8(nmh > hd[c1] ? nmh : hd[c1]);
            }
            uint8x8_t tt8 = vld1_u8(tt + (tx >> 1));
            if (!vget_lane_u64(vreinterpret_u64_u8(tt8), 0)) {
                vst1q_u8(out0 + tx, vdupq_n_u8(0));
                vst1q_u8(out1 + tx, vdupq_n_u8(0));
            } else {
                uint8x16_t l0 = vminq_u8(vminq_u8(vextq_u8(prev_l0, cur_l0, 15), cur_l0), vextq_u8(cur_l0, nxt_l0, 1));
                uint8x16_t h0 = vmaxq_u8(vmaxq_u8(vextq_u8(prev_h0, cur_h0, 15), cur_h0), vextq_u8(cur_h0, nxt_h0, 1));
                uint8x16_t l1 = vminq_u8(vminq_u8(vextq_u8(prev_l1, cur_l1, 15), cur_l1), vextq_u8(cur_l1, nxt_l1, 1));
                uint8x16_t h1 = vmaxq_u8(vmaxq_u8(vextq_u8(prev_h1, cur_h1, 15), cur_h1), vextq_u8(cur_h1, nxt_h1, 1));
                uint8x8_t fl8 = vld1_u8(fl + (tx >> 1));
                uint8x8x2_t ttz = vzip_u8(tt8, tt8), flz = vzip_u8(fl8, fl8);
                uint8x16_t htile_v = vcombine_u8(ttz.val[0], ttz.val[1]);
                uint8x16_t floor = vmaxq_u8(vcombine_u8(flz.val[0], flz.val[1]), vcmin);
                vst1q_u8(out0 + tx, capped_half_threshold(l0, h0, htile_v, floor, limit_half_cap));
                vst1q_u8(out1 + tx, capped_half_threshold(l1, h1, htile_v, floor, limit_half_cap));
            }
            prev_l0 = cur_l0, cur_l0 = nxt_l0;
            prev_h0 = cur_h0, cur_h0 = nxt_h0;
            prev_l1 = cur_l1, cur_l1 = nxt_l1;
            prev_h1 = cur_h1, cur_h1 = nxt_h1;
        }
        if ((hw2 & ~1) > tx) {
            const int j = (hw2 & ~1) - 16, p = j - 1, r = j + 16 < hw2 ? j + 16 : hw2 - 1;
            const uint8_t pml = lm0[p] < lm1[p] ? lm0[p] : lm1[p], pmh = hm0[p] > hm1[p] ? hm0[p] : hm1[p];
            const uint8_t rml = lm0[r] < lm1[r] ? lm0[r] : lm1[r], rmh = hm0[r] > hm1[r] ? hm0[r] : hm1[r];
            uint8x16_t cml = vminq_u8(vld1q_u8(lm0 + j), vld1q_u8(lm1 + j));
            uint8x16_t cmh = vmaxq_u8(vld1q_u8(hm0 + j), vld1q_u8(hm1 + j));
            uint8x16_t cl0 = vminq_u8(vld1q_u8(lu + j), cml), cl1 = vminq_u8(cml, vld1q_u8(ld + j));
            uint8x16_t ch0 = vmaxq_u8(vld1q_u8(hu + j), cmh), ch1 = vmaxq_u8(cmh, vld1q_u8(hd + j));
            uint8x16_t l0 = vminq_u8(vminq_u8(vextq_u8(vdupq_n_u8(lu[p] < pml ? lu[p] : pml), cl0, 15), cl0),
                                     vextq_u8(cl0, vdupq_n_u8(lu[r] < rml ? lu[r] : rml), 1));
            uint8x16_t h0 = vmaxq_u8(vmaxq_u8(vextq_u8(vdupq_n_u8(hu[p] > pmh ? hu[p] : pmh), ch0, 15), ch0),
                                     vextq_u8(ch0, vdupq_n_u8(hu[r] > rmh ? hu[r] : rmh), 1));
            uint8x16_t l1 = vminq_u8(vminq_u8(vextq_u8(vdupq_n_u8(pml < ld[p] ? pml : ld[p]), cl1, 15), cl1),
                                     vextq_u8(cl1, vdupq_n_u8(rml < ld[r] ? rml : ld[r]), 1));
            uint8x16_t h1 = vmaxq_u8(vmaxq_u8(vextq_u8(vdupq_n_u8(pmh > hd[p] ? pmh : hd[p]), ch1, 15), ch1),
                                     vextq_u8(ch1, vdupq_n_u8(rmh > hd[r] ? rmh : hd[r]), 1));
            uint8x8_t tt8 = vld1_u8(tt + (j >> 1)), fl8 = vld1_u8(fl + (j >> 1));
            uint8x8x2_t ttz = vzip_u8(tt8, tt8), flz = vzip_u8(fl8, fl8);
            uint8x16_t htile_v = vcombine_u8(ttz.val[0], ttz.val[1]);
            uint8x16_t floor = vmaxq_u8(vcombine_u8(flz.val[0], flz.val[1]), vcmin);
            vst1q_u8(out0 + j, capped_half_threshold(l0, h0, htile_v, floor, limit_half_cap));
            vst1q_u8(out1 + j, capped_half_threshold(l1, h1, htile_v, floor, limit_half_cap));
            tx = hw2 & ~1;
        }
    }
#elif defined(NAPA_SSE2)
    /* The NEON loop's twin (see tile_row_threshold_plain's). */
    if (has_two && hw2 >= 16) {
        const __m128i vcmin = _mm_set1_epi8((char)contrast_min), zero = _mm_setzero_si128();
        __m128i ml, mh;
        ml = _mm_min_epu8(_mm_loadu_si128((const __m128i *)lm0), _mm_loadu_si128((const __m128i *)lm1));
        mh = _mm_max_epu8(_mm_loadu_si128((const __m128i *)hm0), _mm_loadu_si128((const __m128i *)hm1));
        __m128i cur_l0 = _mm_min_epu8(_mm_loadu_si128((const __m128i *)lu), ml);
        __m128i cur_l1 = _mm_min_epu8(ml, _mm_loadu_si128((const __m128i *)ld));
        __m128i cur_h0 = _mm_max_epu8(_mm_loadu_si128((const __m128i *)hu), mh);
        __m128i cur_h1 = _mm_max_epu8(mh, _mm_loadu_si128((const __m128i *)hd));
        __m128i prev_l0 = _mm_slli_si128(cur_l0, 15), prev_l1 = _mm_slli_si128(cur_l1, 15);
        __m128i prev_h0 = _mm_slli_si128(cur_h0, 15), prev_h1 = _mm_slli_si128(cur_h1, 15);
        for (; tx + 16 <= hw2; tx += 16) {
            __m128i nxt_l0, nxt_l1, nxt_h0, nxt_h1;
            if (tx + 32 <= hw2) {
                __m128i nml, nmh;
                nml = _mm_min_epu8(_mm_loadu_si128((const __m128i *)(lm0 + tx + 16)), _mm_loadu_si128((const __m128i *)(lm1 + tx + 16)));
                nmh = _mm_max_epu8(_mm_loadu_si128((const __m128i *)(hm0 + tx + 16)), _mm_loadu_si128((const __m128i *)(hm1 + tx + 16)));
                nxt_l0 = _mm_min_epu8(_mm_loadu_si128((const __m128i *)(lu + tx + 16)), nml);
                nxt_l1 = _mm_min_epu8(nml, _mm_loadu_si128((const __m128i *)(ld + tx + 16)));
                nxt_h0 = _mm_max_epu8(_mm_loadu_si128((const __m128i *)(hu + tx + 16)), nmh);
                nxt_h1 = _mm_max_epu8(nmh, _mm_loadu_si128((const __m128i *)(hd + tx + 16)));
            } else {
                const int c1 = tx + 16 < hw2 ? tx + 16 : hw2 - 1;
                const uint8_t nml = lm0[c1] < lm1[c1] ? lm0[c1] : lm1[c1];
                const uint8_t nmh = hm0[c1] > hm1[c1] ? hm0[c1] : hm1[c1];
                nxt_l0 = sse2_after(lu[c1] < nml ? lu[c1] : nml);
                nxt_l1 = sse2_after(nml < ld[c1] ? nml : ld[c1]);
                nxt_h0 = sse2_after(hu[c1] > nmh ? hu[c1] : nmh);
                nxt_h1 = sse2_after(nmh > hd[c1] ? nmh : hd[c1]);
            }
            uint64_t tt64;
            memcpy(&tt64, tt + (tx >> 1), sizeof tt64);
            if (!tt64) {
                _mm_storeu_si128((__m128i *)(out0 + tx), zero);
                _mm_storeu_si128((__m128i *)(out1 + tx), zero);
            } else {
                const __m128i l0 = sse2_min3_h(prev_l0, cur_l0, nxt_l0), h0 = sse2_max3_h(prev_h0, cur_h0, nxt_h0);
                const __m128i l1 = sse2_min3_h(prev_l1, cur_l1, nxt_l1), h1 = sse2_max3_h(prev_h1, cur_h1, nxt_h1);
                const __m128i fl8 = _mm_loadl_epi64((const __m128i *)(fl + (tx >> 1)));
                const __m128i tt8 = _mm_loadl_epi64((const __m128i *)(tt + (tx >> 1)));
                const __m128i htile = _mm_unpacklo_epi8(tt8, tt8);
                const __m128i floor = _mm_max_epu8(_mm_unpacklo_epi8(fl8, fl8), vcmin);
                _mm_storeu_si128((__m128i *)(out0 + tx), sse2_half_threshold(l0, h0, floor, &htile, limit_half_cap));
                _mm_storeu_si128((__m128i *)(out1 + tx), sse2_half_threshold(l1, h1, floor, &htile, limit_half_cap));
            }
            prev_l0 = cur_l0, cur_l0 = nxt_l0;
            prev_h0 = cur_h0, cur_h0 = nxt_h0;
            prev_l1 = cur_l1, cur_l1 = nxt_l1;
            prev_h1 = cur_h1, cur_h1 = nxt_h1;
        }
        if ((hw2 & ~1) > tx) {
            const int j = (hw2 & ~1) - 16, p = j - 1, r = j + 16 < hw2 ? j + 16 : hw2 - 1;
            const uint8_t pml = lm0[p] < lm1[p] ? lm0[p] : lm1[p], pmh = hm0[p] > hm1[p] ? hm0[p] : hm1[p];
            const uint8_t rml = lm0[r] < lm1[r] ? lm0[r] : lm1[r], rmh = hm0[r] > hm1[r] ? hm0[r] : hm1[r];
            __m128i cml, cmh;
            cml = _mm_min_epu8(_mm_loadu_si128((const __m128i *)(lm0 + j)), _mm_loadu_si128((const __m128i *)(lm1 + j)));
            cmh = _mm_max_epu8(_mm_loadu_si128((const __m128i *)(hm0 + j)), _mm_loadu_si128((const __m128i *)(hm1 + j)));
            const __m128i cl0 = _mm_min_epu8(_mm_loadu_si128((const __m128i *)(lu + j)), cml);
            const __m128i cl1 = _mm_min_epu8(cml, _mm_loadu_si128((const __m128i *)(ld + j)));
            const __m128i ch0 = _mm_max_epu8(_mm_loadu_si128((const __m128i *)(hu + j)), cmh);
            const __m128i ch1 = _mm_max_epu8(cmh, _mm_loadu_si128((const __m128i *)(hd + j)));
            const __m128i l0 = sse2_min3_h(sse2_before(lu[p] < pml ? lu[p] : pml), cl0, sse2_after(lu[r] < rml ? lu[r] : rml));
            const __m128i h0 = sse2_max3_h(sse2_before(hu[p] > pmh ? hu[p] : pmh), ch0, sse2_after(hu[r] > rmh ? hu[r] : rmh));
            const __m128i l1 = sse2_min3_h(sse2_before(pml < ld[p] ? pml : ld[p]), cl1, sse2_after(rml < ld[r] ? rml : ld[r]));
            const __m128i h1 = sse2_max3_h(sse2_before(pmh > hd[p] ? pmh : hd[p]), ch1, sse2_after(rmh > hd[r] ? rmh : hd[r]));
            const __m128i tt8 = _mm_loadl_epi64((const __m128i *)(tt + (j >> 1)));
            const __m128i fl8 = _mm_loadl_epi64((const __m128i *)(fl + (j >> 1)));
            const __m128i htile = _mm_unpacklo_epi8(tt8, tt8);
            const __m128i floor = _mm_max_epu8(_mm_unpacklo_epi8(fl8, fl8), vcmin);
            _mm_storeu_si128((__m128i *)(out0 + j), sse2_half_threshold(l0, h0, floor, &htile, limit_half_cap));
            _mm_storeu_si128((__m128i *)(out1 + j), sse2_half_threshold(l1, h1, floor, &htile, limit_half_cap));
            tx = hw2 & ~1;
        }
    }
#else
    {
        /* Without SIMD, separably a chunk at a time as in tile_row_threshold_plain: both half rows' column
         * extrema, each half tile's tile threshold and floor expanded to its two columns, then horizontal
         * three-taps. The chunk is even, so tx >> 1 starts each chunk on a whole tile. */
        uint8_t l0[THRESHOLD_CHUNK + 2], h0[THRESHOLD_CHUNK + 2], l1[THRESHOLD_CHUNK + 2], h1[THRESHOLD_CHUNK + 2];
        uint8_t tv[THRESHOLD_CHUNK + 1], fv[THRESHOLD_CHUNK + 1];
        for (; tx < hw2; tx += THRESHOLD_CHUNK) {
            const int n = hw2 - tx < THRESHOLD_CHUNK ? hw2 - tx : THRESHOLD_CHUNK;
            const int x0 = tx > 0 ? tx - 1 : 0, x2 = tx + n < hw2 ? tx + n : hw2 - 1;
            const int at[3] = {x0, tx, x2}, to[3] = {0, 1, n + 1}, len[3] = {1, n, 1};
            for (int k = 0; k < 3; k++)
                half_column_extrema(lu + at[k], lm0 + at[k], lm1 + at[k], ld + at[k], hu + at[k], hm0 + at[k],
                                    hm1 + at[k], hd + at[k], l0 + to[k], h0 + to[k], l1 + to[k], h1 + to[k], len[k]);
            expand2(tv, tt + (tx >> 1), (n + 1) >> 1);
            expand2(fv, fl + (tx >> 1), (n + 1) >> 1);
            for (int i = 0; i < n; i++) {
                uint8_t l = l0[i + 1], h = h0[i + 1];
                l = l0[i] < l ? l0[i] : l;
                l = l0[i + 2] < l ? l0[i + 2] : l;
                h = h0[i] > h ? h0[i] : h;
                h = h0[i + 2] > h ? h0[i + 2] : h;
                out0[tx + i] = half_threshold(l, h, tv[i], fv[i], contrast_min, limit_half_cap);
            }
            if (has_two)
                for (int i = 0; i < n; i++) {
                    uint8_t l = l1[i + 1], h = h1[i + 1];
                    l = l1[i] < l ? l1[i] : l;
                    l = l1[i + 2] < l ? l1[i + 2] : l;
                    h = h1[i] > h ? h1[i] : h;
                    h = h1[i + 2] > h ? h1[i + 2] : h;
                    out1[tx + i] = half_threshold(l, h, tv[i], fv[i], contrast_min, limit_half_cap);
                }
        }
    }
#endif
    for (; tx < hw2; tx++) { /* SIMD: a single half row, or fewer than 16 half tiles */
        const int x0 = tx > 0 ? tx - 1 : 0, x2 = tx + 1 < hw2 ? tx + 1 : hw2 - 1;
        uint8_t ml0 = lm0[x0] < lm1[x0] ? lm0[x0] : lm1[x0], mh0 = hm0[x0] > hm1[x0] ? hm0[x0] : hm1[x0];
        uint8_t ml1 = lm0[tx] < lm1[tx] ? lm0[tx] : lm1[tx], mh1 = hm0[tx] > hm1[tx] ? hm0[tx] : hm1[tx];
        uint8_t ml2 = lm0[x2] < lm1[x2] ? lm0[x2] : lm1[x2], mh2 = hm0[x2] > hm1[x2] ? hm0[x2] : hm1[x2];
        uint8_t l0 = lu[tx] < ml1 ? lu[tx] : ml1, h0 = hu[tx] > mh1 ? hu[tx] : mh1;
        uint8_t a = lu[x0] < ml0 ? lu[x0] : ml0, b = lu[x2] < ml2 ? lu[x2] : ml2;
        if (a < l0) l0 = a;
        if (b < l0) l0 = b;
        a = hu[x0] > mh0 ? hu[x0] : mh0, b = hu[x2] > mh2 ? hu[x2] : mh2;
        if (a > h0) h0 = a;
        if (b > h0) h0 = b;
        const uint8_t fv = fl[tx >> 1], tv = tt[tx >> 1];
        out0[tx] = half_threshold(l0, h0, tv, fv, contrast_min, limit_half_cap);
        if (has_two) {
            uint8_t l1 = ml1 < ld[tx] ? ml1 : ld[tx], h1 = mh1 > hd[tx] ? mh1 : hd[tx];
            a = ml0 < ld[x0] ? ml0 : ld[x0], b = ml2 < ld[x2] ? ml2 : ld[x2];
            if (a < l1) l1 = a;
            if (b < l1) l1 = b;
            a = mh0 > hd[x0] ? mh0 : hd[x0], b = mh2 > hd[x2] ? mh2 : hd[x2];
            if (a > h1) h1 = a;
            if (b > h1) h1 = b;
            out1[tx] = half_threshold(l1, h1, tv, fv, contrast_min, limit_half_cap);
        }
    }
    memset(out0 + hw2, 0, 32);
    if (has_two) memset(out1 + hw2, 0, 32);
}

#ifdef NAPA_SSSE3_DISPATCH
__attribute__((target("ssse3")))
static inline __m128i ssse3_min3_h(__m128i prev, __m128i cur, __m128i next) {
    return _mm_min_epu8(_mm_min_epu8(_mm_alignr_epi8(cur, prev, 15), cur), _mm_alignr_epi8(next, cur, 1));
}
__attribute__((target("ssse3")))
static inline __m128i ssse3_max3_h(__m128i prev, __m128i cur, __m128i next) {
    return _mm_max_epu8(_mm_max_epu8(_mm_alignr_epi8(cur, prev, 15), cur), _mm_alignr_epi8(next, cur, 1));
}
__attribute__((target("ssse3")))
static NAPA_NOINLINE unsigned tile_row_threshold_plain_ssse3(const uint8_t *NAPA_RESTRICT lo_u,
                                                             const uint8_t *NAPA_RESTRICT lo_m,
                                                             const uint8_t *NAPA_RESTRICT lo_d,
                                                             const uint8_t *NAPA_RESTRICT hi_u,
                                                             const uint8_t *NAPA_RESTRICT hi_m,
                                                             const uint8_t *NAPA_RESTRICT hi_d,
                                                             const uint8_t *NAPA_RESTRICT fl,
                                                             uint8_t *NAPA_RESTRICT tt, int tw,
                                                             uint8_t contrast_min, uint8_t rfloor) {
    int tx = 0;
    uint8_t any = 0, high_floor = 0;
    if (tw >= 16) {
        const __m128i vcmin = _mm_set1_epi8((char)contrast_min), vrf = _mm_set1_epi8((char)rfloor);
        const __m128i zero = _mm_setzero_si128();
        __m128i vany = zero, vhf = zero, cur_l, cur_h;
        sse2_column_extrema(lo_u, lo_m, lo_d, hi_u, hi_m, hi_d, 0, &cur_l, &cur_h);
        __m128i prev_l = _mm_slli_si128(cur_l, 15), prev_h = _mm_slli_si128(cur_h, 15);
        for (; tx + 16 <= tw; tx += 16) {
            __m128i nxt_l, nxt_h;
            if (tx + 32 <= tw) sse2_column_extrema(lo_u, lo_m, lo_d, hi_u, hi_m, hi_d, tx + 16, &nxt_l, &nxt_h);
            else {
                const int c1 = tx + 16 < tw ? tx + 16 : tw - 1;
                uint8_t rl = lo_m[c1], rh = hi_m[c1];
                if (lo_u[c1] < rl) rl = lo_u[c1];
                if (lo_d[c1] < rl) rl = lo_d[c1];
                if (hi_u[c1] > rh) rh = hi_u[c1];
                if (hi_d[c1] > rh) rh = hi_d[c1];
                nxt_l = sse2_after(rl);
                nxt_h = sse2_after(rh);
            }
            const __m128i fv = _mm_loadu_si128((const __m128i *)(fl + tx));
            const __m128i t = sse2_tile_threshold(ssse3_min3_h(prev_l, cur_l, nxt_l), ssse3_max3_h(prev_h, cur_h, nxt_h),
                                                  _mm_max_epu8(fv, vcmin));
            _mm_storeu_si128((__m128i *)(tt + tx), t);
            vany = _mm_or_si128(vany, t);
            vhf = _mm_or_si128(vhf, _mm_subs_epu8(fv, vrf));
            prev_l = cur_l, cur_l = nxt_l;
            prev_h = cur_h, cur_h = nxt_h;
        }
        if (tx < tw) {
            const int j = tw - 16, p = j - 1;
            uint8_t pl = lo_m[p], ph = hi_m[p];
            if (lo_u[p] < pl) pl = lo_u[p];
            if (lo_d[p] < pl) pl = lo_d[p];
            if (hi_u[p] > ph) ph = hi_u[p];
            if (hi_d[p] > ph) ph = hi_d[p];
            __m128i cl, ch;
            sse2_column_extrema(lo_u, lo_m, lo_d, hi_u, hi_m, hi_d, j, &cl, &ch);
            const __m128i fv = _mm_loadu_si128((const __m128i *)(fl + j));
            const __m128i t = sse2_tile_threshold(ssse3_min3_h(sse2_before(pl), cl, _mm_srli_si128(cl, 15)),
                                                  ssse3_max3_h(sse2_before(ph), ch, _mm_srli_si128(ch, 15)),
                                                  _mm_max_epu8(fv, vcmin));
            _mm_storeu_si128((__m128i *)(tt + j), t);
            vany = _mm_or_si128(vany, t);
            vhf = _mm_or_si128(vhf, _mm_subs_epu8(fv, vrf));
            tx = tw;
        }
        any = _mm_movemask_epi8(_mm_cmpeq_epi8(vany, zero)) != 0xffff;
        high_floor = _mm_movemask_epi8(_mm_cmpeq_epi8(vhf, zero)) != 0xffff;
    }
    for (; tx < tw; tx++) {
        const int x0 = tx > 0 ? tx - 1 : 0, x2 = tx + 1 < tw ? tx + 1 : tw - 1;
        uint8_t l = lo_m[tx], h = hi_m[tx];
        if (lo_u[tx] < l) l = lo_u[tx];
        if (lo_d[tx] < l) l = lo_d[tx];
        if (lo_u[x0] < l) l = lo_u[x0];
        if (lo_m[x0] < l) l = lo_m[x0];
        if (lo_d[x0] < l) l = lo_d[x0];
        if (lo_u[x2] < l) l = lo_u[x2];
        if (lo_m[x2] < l) l = lo_m[x2];
        if (lo_d[x2] < l) l = lo_d[x2];
        if (hi_u[tx] > h) h = hi_u[tx];
        if (hi_d[tx] > h) h = hi_d[tx];
        if (hi_u[x0] > h) h = hi_u[x0];
        if (hi_m[x0] > h) h = hi_m[x0];
        if (hi_d[x0] > h) h = hi_d[x0];
        if (hi_u[x2] > h) h = hi_u[x2];
        if (hi_m[x2] > h) h = hi_m[x2];
        if (hi_d[x2] > h) h = hi_d[x2];
        uint8_t t = (uint8_t)(h - l) >= fl[tx] && (uint8_t)(h - l) >= contrast_min ? (uint8_t)((l + h + 1) >> 1) : 0;
        tt[tx] = t;
        any |= t;
        high_floor |= fl[tx] > rfloor;
    }
    return (unsigned)(any != 0) | ((unsigned)(high_floor != 0) << 1);
}
__attribute__((target("ssse3")))
static NAPA_NOINLINE void half_rows_threshold_ssse3(const uint8_t *NAPA_RESTRICT lu, const uint8_t *NAPA_RESTRICT lm0,
                                                    const uint8_t *NAPA_RESTRICT lm1, const uint8_t *NAPA_RESTRICT ld,
                                                    const uint8_t *NAPA_RESTRICT hu, const uint8_t *NAPA_RESTRICT hm0,
                                                    const uint8_t *NAPA_RESTRICT hm1, const uint8_t *NAPA_RESTRICT hd,
                                                    const uint8_t *NAPA_RESTRICT tt, const uint8_t *NAPA_RESTRICT fl,
                                                    uint8_t *NAPA_RESTRICT out0, uint8_t *NAPA_RESTRICT out1,
                                                    int hw2, int has_two, uint8_t contrast_min, int limit_half_cap) {
    int tx = 0;
    if (has_two && hw2 >= 16) {
        const __m128i vcmin = _mm_set1_epi8((char)contrast_min), zero = _mm_setzero_si128();
        __m128i ml = _mm_min_epu8(_mm_loadu_si128((const __m128i *)lm0), _mm_loadu_si128((const __m128i *)lm1));
        __m128i mh = _mm_max_epu8(_mm_loadu_si128((const __m128i *)hm0), _mm_loadu_si128((const __m128i *)hm1));
        __m128i cur_l0 = _mm_min_epu8(_mm_loadu_si128((const __m128i *)lu), ml);
        __m128i cur_l1 = _mm_min_epu8(ml, _mm_loadu_si128((const __m128i *)ld));
        __m128i cur_h0 = _mm_max_epu8(_mm_loadu_si128((const __m128i *)hu), mh);
        __m128i cur_h1 = _mm_max_epu8(mh, _mm_loadu_si128((const __m128i *)hd));
        __m128i prev_l0 = _mm_slli_si128(cur_l0, 15), prev_l1 = _mm_slli_si128(cur_l1, 15);
        __m128i prev_h0 = _mm_slli_si128(cur_h0, 15), prev_h1 = _mm_slli_si128(cur_h1, 15);
        for (; tx + 16 <= hw2; tx += 16) {
            __m128i nxt_l0, nxt_l1, nxt_h0, nxt_h1;
            if (tx + 32 <= hw2) {
                __m128i nml = _mm_min_epu8(_mm_loadu_si128((const __m128i *)(lm0 + tx + 16)), _mm_loadu_si128((const __m128i *)(lm1 + tx + 16)));
                __m128i nmh = _mm_max_epu8(_mm_loadu_si128((const __m128i *)(hm0 + tx + 16)), _mm_loadu_si128((const __m128i *)(hm1 + tx + 16)));
                nxt_l0 = _mm_min_epu8(_mm_loadu_si128((const __m128i *)(lu + tx + 16)), nml);
                nxt_l1 = _mm_min_epu8(nml, _mm_loadu_si128((const __m128i *)(ld + tx + 16)));
                nxt_h0 = _mm_max_epu8(_mm_loadu_si128((const __m128i *)(hu + tx + 16)), nmh);
                nxt_h1 = _mm_max_epu8(nmh, _mm_loadu_si128((const __m128i *)(hd + tx + 16)));
            } else {
                const int c1 = tx + 16 < hw2 ? tx + 16 : hw2 - 1;
                const uint8_t nml = lm0[c1] < lm1[c1] ? lm0[c1] : lm1[c1];
                const uint8_t nmh = hm0[c1] > hm1[c1] ? hm0[c1] : hm1[c1];
                nxt_l0 = sse2_after(lu[c1] < nml ? lu[c1] : nml);
                nxt_l1 = sse2_after(nml < ld[c1] ? nml : ld[c1]);
                nxt_h0 = sse2_after(hu[c1] > nmh ? hu[c1] : nmh);
                nxt_h1 = sse2_after(nmh > hd[c1] ? nmh : hd[c1]);
            }
            uint64_t tt64;
            memcpy(&tt64, tt + (tx >> 1), sizeof tt64);
            if (!tt64) {
                _mm_storeu_si128((__m128i *)(out0 + tx), zero);
                _mm_storeu_si128((__m128i *)(out1 + tx), zero);
            } else {
                const __m128i l0 = ssse3_min3_h(prev_l0, cur_l0, nxt_l0), h0 = ssse3_max3_h(prev_h0, cur_h0, nxt_h0);
                const __m128i l1 = ssse3_min3_h(prev_l1, cur_l1, nxt_l1), h1 = ssse3_max3_h(prev_h1, cur_h1, nxt_h1);
                const __m128i tt8 = _mm_loadl_epi64((const __m128i *)(tt + (tx >> 1)));
                const __m128i fl8 = _mm_loadl_epi64((const __m128i *)(fl + (tx >> 1)));
                const __m128i htile = _mm_unpacklo_epi8(tt8, tt8);
                const __m128i floor = _mm_max_epu8(_mm_unpacklo_epi8(fl8, fl8), vcmin);
                _mm_storeu_si128((__m128i *)(out0 + tx), sse2_half_threshold(l0, h0, floor, &htile, limit_half_cap));
                _mm_storeu_si128((__m128i *)(out1 + tx), sse2_half_threshold(l1, h1, floor, &htile, limit_half_cap));
            }
            prev_l0 = cur_l0, cur_l0 = nxt_l0;
            prev_h0 = cur_h0, cur_h0 = nxt_h0;
            prev_l1 = cur_l1, cur_l1 = nxt_l1;
            prev_h1 = cur_h1, cur_h1 = nxt_h1;
        }
        if ((hw2 & ~1) > tx) {
            const int j = (hw2 & ~1) - 16, p = j - 1, r = j + 16 < hw2 ? j + 16 : hw2 - 1;
            const uint8_t pml = lm0[p] < lm1[p] ? lm0[p] : lm1[p], pmh = hm0[p] > hm1[p] ? hm0[p] : hm1[p];
            const uint8_t rml = lm0[r] < lm1[r] ? lm0[r] : lm1[r], rmh = hm0[r] > hm1[r] ? hm0[r] : hm1[r];
            __m128i cml = _mm_min_epu8(_mm_loadu_si128((const __m128i *)(lm0 + j)), _mm_loadu_si128((const __m128i *)(lm1 + j)));
            __m128i cmh = _mm_max_epu8(_mm_loadu_si128((const __m128i *)(hm0 + j)), _mm_loadu_si128((const __m128i *)(hm1 + j)));
            const __m128i cl0 = _mm_min_epu8(_mm_loadu_si128((const __m128i *)(lu + j)), cml);
            const __m128i cl1 = _mm_min_epu8(cml, _mm_loadu_si128((const __m128i *)(ld + j)));
            const __m128i ch0 = _mm_max_epu8(_mm_loadu_si128((const __m128i *)(hu + j)), cmh);
            const __m128i ch1 = _mm_max_epu8(cmh, _mm_loadu_si128((const __m128i *)(hd + j)));
            const __m128i l0 = ssse3_min3_h(sse2_before(lu[p] < pml ? lu[p] : pml), cl0, sse2_after(lu[r] < rml ? lu[r] : rml));
            const __m128i h0 = ssse3_max3_h(sse2_before(hu[p] > pmh ? hu[p] : pmh), ch0, sse2_after(hu[r] > rmh ? hu[r] : rmh));
            const __m128i l1 = ssse3_min3_h(sse2_before(pml < ld[p] ? pml : ld[p]), cl1, sse2_after(rml < ld[r] ? rml : ld[r]));
            const __m128i h1 = ssse3_max3_h(sse2_before(pmh > hd[p] ? pmh : hd[p]), ch1, sse2_after(rmh > hd[r] ? rmh : hd[r]));
            const __m128i tt8 = _mm_loadl_epi64((const __m128i *)(tt + (j >> 1)));
            const __m128i fl8 = _mm_loadl_epi64((const __m128i *)(fl + (j >> 1)));
            const __m128i htile = _mm_unpacklo_epi8(tt8, tt8);
            const __m128i floor = _mm_max_epu8(_mm_unpacklo_epi8(fl8, fl8), vcmin);
            _mm_storeu_si128((__m128i *)(out0 + j), sse2_half_threshold(l0, h0, floor, &htile, limit_half_cap));
            _mm_storeu_si128((__m128i *)(out1 + j), sse2_half_threshold(l1, h1, floor, &htile, limit_half_cap));
            tx = hw2 & ~1;
        }
    }
    for (; tx < hw2; tx++) {
        const int x0 = tx > 0 ? tx - 1 : 0, x2 = tx + 1 < hw2 ? tx + 1 : hw2 - 1;
        uint8_t ml0 = lm0[x0] < lm1[x0] ? lm0[x0] : lm1[x0], mh0 = hm0[x0] > hm1[x0] ? hm0[x0] : hm1[x0];
        uint8_t ml1 = lm0[tx] < lm1[tx] ? lm0[tx] : lm1[tx], mh1 = hm0[tx] > hm1[tx] ? hm0[tx] : hm1[tx];
        uint8_t ml2 = lm0[x2] < lm1[x2] ? lm0[x2] : lm1[x2], mh2 = hm0[x2] > hm1[x2] ? hm0[x2] : hm1[x2];
        uint8_t l0 = lu[tx] < ml1 ? lu[tx] : ml1, h0 = hu[tx] > mh1 ? hu[tx] : mh1;
        uint8_t a = lu[x0] < ml0 ? lu[x0] : ml0, b = lu[x2] < ml2 ? lu[x2] : ml2;
        if (a < l0) l0 = a;
        if (b < l0) l0 = b;
        a = hu[x0] > mh0 ? hu[x0] : mh0, b = hu[x2] > mh2 ? hu[x2] : mh2;
        if (a > h0) h0 = a;
        if (b > h0) h0 = b;
        const uint8_t fv = fl[tx >> 1], tv = tt[tx >> 1];
        out0[tx] = half_threshold(l0, h0, tv, fv, contrast_min, limit_half_cap);
        if (has_two) {
            uint8_t l1 = ml1 < ld[tx] ? ml1 : ld[tx], h1 = mh1 > hd[tx] ? mh1 : hd[tx];
            a = ml0 < ld[x0] ? ml0 : ld[x0], b = ml2 < ld[x2] ? ml2 : ld[x2];
            if (a < l1) l1 = a;
            if (b < l1) l1 = b;
            a = mh0 > hd[x0] ? mh0 : hd[x0], b = mh2 > hd[x2] ? mh2 : hd[x2];
            if (a > h1) h1 = a;
            if (b > h1) h1 = b;
            out1[tx] = half_threshold(l1, h1, tv, fv, contrast_min, limit_half_cap);
        }
    }
    memset(out0 + hw2, 0, 32);
    if (has_two) memset(out1 + hw2, 0, 32);
}
#endif

/* ---- Row-pair labelling: ordinary detection (no split, no shadow).
 * Labelling runs of each row pair's union follows PR23's row-pair scan,
 * 7735f7a2e41b40584cd48a7f07c0bd947c4993c2 (same project/license), extended to keep corner contacts exact.
 *
 * Rows go in pairs from each tile row's first row, so a pair's top row y is even; a level's odd last row
 * is a pair alone. A run of the pair's union (samples where either row is dark) is one 8-connected
 * piece of the two rows, unless the rows meet inside it only diagonally at a corner that single-row
 * labelling keeps apart (separate_corner_contact). A pair without such a corner is labelled as its
 * union runs (napa_run.rows 1, 2 or 3), about half as many union-find nodes as single rows. A pair
 * with one (a few percent of pairs) keeps its single-row runs, top row first (rows 1, y their own
 * row), joined exactly as single-row labelling joins them. Either way the runs the next pair can
 * touch (all union runs, or the bottom row's runs) are disjoint and separated by columns where the
 * pair's bottom row is empty, which makes the window test in join_above exact.
 *
 * Runs are stored in the order single-row labelling first meets them, so union by smaller index keeps
 * each blob's root, and the blobs' numbering, as single-row labelling has them. napa_detect's resolve
 * and extremes passes (comp_add_pair_run) read the rows' extents and counts from det->level_bits. */

/* Append the runs whose edges index_edges found, as row y's runs (rows 1). */
static NAPA_FORCE_INLINE int runs_from_edges(const uint64_t *mask, int lw, int words, int y, napa_run *R, int n) {
    int open = 0, x0 = 0;
    for (int w = 0; w < words; w++) {
        for (uint64_t e = mask[w]; e; e &= e - 1) {
            int x = 64 * w + napa_ctz64(e);
            if (!open) {
                x0 = x, open = 1;
            } else {
                R[n].x0 = (uint16_t)x0, R[n].x1 = (uint16_t)(x - 1), R[n].y = (uint16_t)y, R[n].rows = 1;
                n++, open = 0;
            }
        }
    }
    if (open) {
        R[n].x0 = (uint16_t)x0, R[n].x1 = (uint16_t)(lw - 1), R[n].y = (uint16_t)y, R[n].rows = 1;
        n++;
    }
    return n;
}

/* Whether bits lo..hi (lo <= hi) hold a set bit. */
static NAPA_FORCE_INLINE int bits_any(const uint64_t *b, int lo, int hi) {
#if defined(NAPA_SSE2) || (defined(NAPA_NO_SIMD) && (defined(__x86_64__) || defined(_M_X64)))
    /* The row has a spare zero word. An unaligned little-endian load covers
     * short intervals even when the original word boundary falls inside. */
    int high = hi - (lo & ~7);
    if (high < 64) {
        uint64_t v;
        memcpy(&v, (const uint8_t *)b + (lo >> 3), sizeof(v));
        return ((v << (63 - high)) >> (63 - (hi - lo))) != 0;
    }
#endif
    int w = lo >> 6, last = hi >> 6;
    uint64_t v = b[w] & (~(uint64_t)0 << (lo & 63));
    while (w < last && !v) v = b[++w];
    if (w == last) v &= ~(uint64_t)0 >> (63 - (hi & 63));
    return v != 0;
}

/* Word w of the windows where rows up (y - 1) and dn (y) touch as single-row labelling joins them;
 * carry holds the rows' bits 63 of word w - 1 (bit 0 up, bit 1 dn). Window x holds samples x - 1 and
 * x of both rows, so at most one run of each row there, and the rows touch through it when both are
 * dark in it. A window dark only at opposite corners holds a diagonal contact, which the corner rule
 * may keep apart; any other holds an overlap. */
static NAPA_FORCE_INLINE uint64_t boundary_word(const label_context *ctx, int lw, int lh, int factor,
                                                const uint64_t *up, const uint64_t *dn, int w, int y, int *carry) {
    const uint64_t u = up[w], d = dn[w], ul = u << 1 | (uint64_t)(*carry & 1), dl = d << 1 | (uint64_t)(*carry >> 1);
    *carry = (int)(u >> 63) | (int)(d >> 63) << 1;
    uint64_t win = (u | ul) & (d | dl);
    if (!win) return 0;
    /* Bit x of u2 / d2: column x - 2 of up / dn; of u1 / d1: column x + 1 (rows end in a zero padding word). A
     * diagonal at window x touches columns x - 1 and x; separate_bit_contact keeps it only when the dark sample
     * before it and the one after it are dark too, so it is called for no other. */
    /* Only opposite diagonals can be separated. Most adjacent word pairs share their rim. */
    uint64_t diagonals = (u ^ d) & (ul ^ dl) & (u ^ ul);
    if (!diagonals) return win;
    const uint64_t u2 = u << 2 | (w ? up[w - 1] >> 62 : 0), d2 = d << 2 | (w ? dn[w - 1] >> 62 : 0);
    const uint64_t u1 = u >> 1 | up[w + 1] << 63, d1 = d >> 1 | dn[w + 1] << 63;
    const uint64_t kept = ((ul & u2 & d1) | (dl & d2 & u1)) & diagonals;
    for (uint64_t diag = kept; diag; diag &= diag - 1) {
        const int x = 64 * w + napa_ctz64(diag);
        if (separate_bit_contact(ctx, lw, lh, factor, up, dn, x - 1, y, (int)(ul >> (x & 63)) & 1))
            win &= ~((uint64_t)1 << (x & 63));
    }
    return win;
}

/* All the boundary windows. Window lw (in the padding word) is left empty: it holds only column
 * lw - 1, which window lw - 1 holds too. */
static NAPA_FORCE_INLINE void boundary_windows(const label_context *ctx, int lw, int lh, int factor,
                                               const uint64_t *up, const uint64_t *dn, int words, int y,
                                               uint64_t *junction) {
    int carry = 0;
    for (int w = 0; w < words; w++) junction[w] = boundary_word(ctx, lw, lh, factor, up, dn, w, y, &carry);
    junction[words] = 0;
}

/* One pass over a pair's words (has_bottom: whether row y + 1 is in it): emit its union's edge positions as
 * index_edges; at each run's end + 1, whether the run holds top-row (ft) or bottom-row (fb) samples (a
 * row's dark bits lie inside the union's runs, so adding them to the union carries out of exactly the
 * runs holding one); and, given the row above (up), the boundary windows, as boundary_windows. Returns
 * the number of edges, or -1 when the pair's rows meet only diagonally somewhere single-row labelling keeps apart: the pair then
 * keeps single rows, and the windows are incomplete. */
static NAPA_FORCE_INLINE int index_pair(const label_context *ctx, int lw, int lh, int factor, const uint64_t *up,
                                        const uint64_t *top, const uint64_t *bot, int has_bottom, int words, int y,
                                        uint16_t *edges, uint64_t *ft, uint64_t *fb,
                                        uint64_t *junction, int *top_runs, const int hw) {
    uint64_t carry = 0, ct = 0, cb = 0;
    int count = 0, n_top = 0, boundary = 0;
    for (int w = 0; w < words; w++) {
        const uint64_t t = top[w], b = has_bottom ? bot[w] : 0, x = t | b;
        if (!x) {
            /* Only a run from the previous word can end here. */
            if (carry) edges[count++] = (uint16_t)(64 * w);
            ft[w] = ct;
            n_top += (int)ct;
            fb[w] = cb;
            carry = ct = cb = 0;
            if (up) junction[w] = boundary_word(ctx, lw, lh, factor, up, top, w, y, &boundary);
            continue;
        }
        /* Bit x: the rows meet only diagonally between columns x and x + 1 (a row's word past its end
         * is the zero padding word). */
        const uint64_t tn = t >> 1 | top[w + 1] << 63, bn = has_bottom ? b >> 1 | bot[w + 1] << 63 : 0;
        /* As in boundary_word: only diagonals whose dark sample before and after are dark too (bit x of tp / bp:
         * column x - 1; of t2 / b2: column x + 2) can be kept apart by separate_bit_contact. */
        uint64_t diagonal = (t ^ b) & (tn ^ bn) & (t ^ tn);
        if (diagonal) {
            const uint64_t tp = t << 1 | (w ? top[w - 1] >> 63 : 0), t2 = t >> 2 | top[w + 1] << 62;
            const uint64_t bp = has_bottom ? b << 1 | (w ? bot[w - 1] >> 63 : 0) : 0;
            const uint64_t b2 = has_bottom ? b >> 2 | bot[w + 1] << 62 : 0;
            for (uint64_t d = diagonal & ((t & tp & b2) | (b & bp & t2)); d; d &= d - 1) {
                const int at = 64 * w + napa_ctz64(d);
                if (separate_bit_contact(ctx, lw, lh, factor, top, bot, at, y + 1, (int)(t >> (at & 63)) & 1)) return -1;
            }
        }
        const uint64_t e = x ^ (x << 1 | carry);
        carry = x >> 63;
        if (e) {
            uint64_t remaining = e;
            uint16_t *out = edges + count;
            do {
                for (int lane = 0; lane < 4; lane++) {
                    out[lane] = (uint16_t)(64 * w + napa_ctz64(remaining | (UINT64_C(1) << 63)));
                    remaining &= remaining - 1;
                }
                out += 4;
            } while (remaining);
            count += INDEX_POPCOUNT(hw, e);
        }
        uint64_t sum = x + t, v = sum + ct;
        ct = (uint64_t)((sum < x) | (v < sum));
        ft[w] = v & ~x;
        n_top += INDEX_POPCOUNT(hw, ft[w]);
        sum = x + b, v = sum + cb;
        cb = (uint64_t)((sum < x) | (v < sum));
        fb[w] = v & ~x;
        if (up) junction[w] = boundary_word(ctx, lw, lh, factor, up, top, w, y, &boundary);
    }
    ft[words] = ct, fb[words] = cb;
    if (up) junction[words] = 0;
    *top_runs = n_top + (int)ct;
    return count;
}

/* Both rows arrive left to right. Keep a cursor on the first older run
 * that can reach the new one. Its saved representative remains in the same
 * component even if another run has since linked it to an earlier root. */
static NAPA_FORCE_INLINE int join_above(const label_context *ctx, int c, int parent, const row_link **cursor,
                                         const uint64_t *junction) {
    const int x0 = ctx->runs[c].x0, x1 = ctx->runs[c].x1;
    if (!bits_any(junction, x0, x1 + 1)) return parent;
    const row_link *link = *cursor;
    while (link->x1 + 1 < x0) link++;
    *cursor = link;
    if (link[1].x0 > x1 + 1 && parent == c) return link->parent;
    for (; link->x0 <= x1 + 1; link++) {
        int lo = link->x0 > x0 ? link->x0 : x0;
        int hi = (link->x1 < x1 ? link->x1 : x1) + 1;
        if (!bits_any(junction, lo, hi)) continue;
        if (parent == c) parent = link->parent;
        else if (parent != link->parent) union_roots(ctx->parent, parent, link->parent);
    }
    return parent;
}

/* Label row pair y (has_bottom: whether row y + 1 is in it), whose dark bits are in ctx->level_bits, against
 * the pair above's touchable runs (prank is NULL when the rows are not
 * adjacent). Runs are stored in the order single-row labelling meets them first: those dark in the top
 * row, left to right, then the rest, left to right. Union by smaller index then keeps each blob's root
 * at its first sample in raster order. This pair's touchable runs go to rank, left to right, and their
 * end sentinel follows the final run. The scratch rows hold the union's run flags and the fallback
 * single-row edges. ctx->scratch->row_bits holds the boundary windows. */
static NAPA_FORCE_INLINE int label_row_pair(const label_context *ctx, int lw, int lh, int factor, int y, int has_bottom, int n,
                                            const row_link *prank, row_link *rank, uint64_t *mask, int32_t *prefix, uint64_t *scratch[3],
                                            int32_t *tprefix, const int hw) {
    napa_run *R = ctx->runs;
    int32_t *P = ctx->parent;
    const int words = (lw + 63) / 64, stride = words + 1, start = n;
    const uint64_t *top = ctx->level_bits + (size_t)y * stride, *bot = top + stride;
    const uint64_t *up = prank ? top - stride : NULL;
    uint64_t *junction = ctx->scratch->row_bits, *ft = scratch[0], *fb = scratch[1];
    uint16_t *edge = ctx->scratch->row_edges;
    int top_runs;
    int ne = index_pair(ctx, lw, lh, factor, up, top, bot, has_bottom, words, y, edge, ft, fb, junction, &top_runs, hw);
    if (ne >= 0) {
        /* Top-bearing runs precede bottom-only runs in raster order. The
         * carry at each union run's end already counted the top-bearing runs,
         * so both groups can go straight to their final slots. */
#ifdef NAPA_SSSE3_DISPATCH
        const row_link *above = prank;
#endif
        int bottom_slot = n + top_runs;
        if (ne & 1) edge[ne++] = (uint16_t)lw;
        for (int k = 0; k < ne; k += 2) {
            const int x0 = edge[k], end = edge[k + 1], x1 = end - 1;
            const int top_bit = (int)((ft[end >> 6] >> (end & 63)) & 1);
            const int bottom_bit = (int)((fb[end >> 6] >> (end & 63)) & 1);
            const int id = top_bit ? n++ : bottom_slot++;
            R[id] = (napa_run){(uint16_t)x0, (uint16_t)x1, (uint16_t)y, (uint16_t)(top_bit | bottom_bit << 1)};
#ifdef NAPA_SSSE3_DISPATCH
            /* In the POPCNT kernel, each two prior edges before x0 advance past
             * exactly one run whose final contact window is left of x0. */
            if (hw && top_bit && above) prank = above + (edges_before(scratch[2], tprefix, x0, hw) >> 1);
#endif
            P[id] = top_bit && prank ? join_above(ctx, id, id, &prank, junction) : id;
            rank[k / 2] = (row_link){(uint16_t)x0, (uint16_t)x1, P[id]};
        }
#ifdef NAPA_SSSE3_DISPATCH
        /* Save the ranks of this pair's union for the next pair. The top-row
         * fallback index is free between calls. */
        if (hw) index_edges(top, has_bottom ? bot : top, words, scratch[2], tprefix, hw);
#endif
        n = bottom_slot;
        rank[ne / 2] = (row_link){UINT16_MAX, UINT16_MAX, 0};
    } else {
        uint64_t *tmask = scratch[2];
        if (prank) boundary_windows(ctx, lw, lh, factor, up, top, words, y, junction);
        index_edges(top, top, words, tmask, tprefix, hw);
        n = runs_from_edges(tmask, lw, words, y, R, n);
        for (int c = start; c < n; c++) {
            P[c] = prank ? join_above(ctx, c, c, &prank, junction) : c;
        }
        const int mid = n;
        index_edges(bot, bot, words, mask, prefix, hw);
        n = runs_from_edges(mask, lw, words, y + 1, R, n);
        for (int b = mid; b < n; b++) {
            label_indexed_run(ctx, lw, lh, factor, b, start, tmask, tprefix, 0, hw);
            rank[b - mid] = (row_link){R[b].x0, R[b].x1, P[b]};
        }
        rank[n - mid] = (row_link){UINT16_MAX, UINT16_MAX, 0};
#ifdef NAPA_SSSE3_DISPATCH
        /* Only the bottom row is reachable after a single-row fallback. */
        if (hw) {
            memcpy(scratch[2], mask, (size_t)words * sizeof *mask);
            memcpy(tprefix, prefix, (size_t)words * sizeof *prefix);
        }
#endif
    }
    return n;
}

#ifdef NAPA_SSSE3_DISPATCH
typedef char napa_run_pack_check[(sizeof(napa_run) == 8 && offsetof(napa_run, x0) == 0 && offsetof(napa_run, x1) == 2 &&
                                  offsetof(napa_run, y) == 4 && offsetof(napa_run, rows) == 6) ? 1 : -1];
typedef char napa_link_pack_check[(sizeof(row_link) == 8 && offsetof(row_link, x0) == 0 && offsetof(row_link, x1) == 2 &&
                                   offsetof(row_link, parent) == 4) ? 1 : -1];
static const uint16_t __attribute__((aligned(64))) napa_edge_pos16_lut[256][8] = {
{0,0,0,0,0,0,0,0},
{0,0,0,0,0,0,0,0},
{1,0,0,0,0,0,0,0},
{0,1,0,0,0,0,0,0},
{2,0,0,0,0,0,0,0},
{0,2,0,0,0,0,0,0},
{1,2,0,0,0,0,0,0},
{0,1,2,0,0,0,0,0},
{3,0,0,0,0,0,0,0},
{0,3,0,0,0,0,0,0},
{1,3,0,0,0,0,0,0},
{0,1,3,0,0,0,0,0},
{2,3,0,0,0,0,0,0},
{0,2,3,0,0,0,0,0},
{1,2,3,0,0,0,0,0},
{0,1,2,3,0,0,0,0},
{4,0,0,0,0,0,0,0},
{0,4,0,0,0,0,0,0},
{1,4,0,0,0,0,0,0},
{0,1,4,0,0,0,0,0},
{2,4,0,0,0,0,0,0},
{0,2,4,0,0,0,0,0},
{1,2,4,0,0,0,0,0},
{0,1,2,4,0,0,0,0},
{3,4,0,0,0,0,0,0},
{0,3,4,0,0,0,0,0},
{1,3,4,0,0,0,0,0},
{0,1,3,4,0,0,0,0},
{2,3,4,0,0,0,0,0},
{0,2,3,4,0,0,0,0},
{1,2,3,4,0,0,0,0},
{0,1,2,3,4,0,0,0},
{5,0,0,0,0,0,0,0},
{0,5,0,0,0,0,0,0},
{1,5,0,0,0,0,0,0},
{0,1,5,0,0,0,0,0},
{2,5,0,0,0,0,0,0},
{0,2,5,0,0,0,0,0},
{1,2,5,0,0,0,0,0},
{0,1,2,5,0,0,0,0},
{3,5,0,0,0,0,0,0},
{0,3,5,0,0,0,0,0},
{1,3,5,0,0,0,0,0},
{0,1,3,5,0,0,0,0},
{2,3,5,0,0,0,0,0},
{0,2,3,5,0,0,0,0},
{1,2,3,5,0,0,0,0},
{0,1,2,3,5,0,0,0},
{4,5,0,0,0,0,0,0},
{0,4,5,0,0,0,0,0},
{1,4,5,0,0,0,0,0},
{0,1,4,5,0,0,0,0},
{2,4,5,0,0,0,0,0},
{0,2,4,5,0,0,0,0},
{1,2,4,5,0,0,0,0},
{0,1,2,4,5,0,0,0},
{3,4,5,0,0,0,0,0},
{0,3,4,5,0,0,0,0},
{1,3,4,5,0,0,0,0},
{0,1,3,4,5,0,0,0},
{2,3,4,5,0,0,0,0},
{0,2,3,4,5,0,0,0},
{1,2,3,4,5,0,0,0},
{0,1,2,3,4,5,0,0},
{6,0,0,0,0,0,0,0},
{0,6,0,0,0,0,0,0},
{1,6,0,0,0,0,0,0},
{0,1,6,0,0,0,0,0},
{2,6,0,0,0,0,0,0},
{0,2,6,0,0,0,0,0},
{1,2,6,0,0,0,0,0},
{0,1,2,6,0,0,0,0},
{3,6,0,0,0,0,0,0},
{0,3,6,0,0,0,0,0},
{1,3,6,0,0,0,0,0},
{0,1,3,6,0,0,0,0},
{2,3,6,0,0,0,0,0},
{0,2,3,6,0,0,0,0},
{1,2,3,6,0,0,0,0},
{0,1,2,3,6,0,0,0},
{4,6,0,0,0,0,0,0},
{0,4,6,0,0,0,0,0},
{1,4,6,0,0,0,0,0},
{0,1,4,6,0,0,0,0},
{2,4,6,0,0,0,0,0},
{0,2,4,6,0,0,0,0},
{1,2,4,6,0,0,0,0},
{0,1,2,4,6,0,0,0},
{3,4,6,0,0,0,0,0},
{0,3,4,6,0,0,0,0},
{1,3,4,6,0,0,0,0},
{0,1,3,4,6,0,0,0},
{2,3,4,6,0,0,0,0},
{0,2,3,4,6,0,0,0},
{1,2,3,4,6,0,0,0},
{0,1,2,3,4,6,0,0},
{5,6,0,0,0,0,0,0},
{0,5,6,0,0,0,0,0},
{1,5,6,0,0,0,0,0},
{0,1,5,6,0,0,0,0},
{2,5,6,0,0,0,0,0},
{0,2,5,6,0,0,0,0},
{1,2,5,6,0,0,0,0},
{0,1,2,5,6,0,0,0},
{3,5,6,0,0,0,0,0},
{0,3,5,6,0,0,0,0},
{1,3,5,6,0,0,0,0},
{0,1,3,5,6,0,0,0},
{2,3,5,6,0,0,0,0},
{0,2,3,5,6,0,0,0},
{1,2,3,5,6,0,0,0},
{0,1,2,3,5,6,0,0},
{4,5,6,0,0,0,0,0},
{0,4,5,6,0,0,0,0},
{1,4,5,6,0,0,0,0},
{0,1,4,5,6,0,0,0},
{2,4,5,6,0,0,0,0},
{0,2,4,5,6,0,0,0},
{1,2,4,5,6,0,0,0},
{0,1,2,4,5,6,0,0},
{3,4,5,6,0,0,0,0},
{0,3,4,5,6,0,0,0},
{1,3,4,5,6,0,0,0},
{0,1,3,4,5,6,0,0},
{2,3,4,5,6,0,0,0},
{0,2,3,4,5,6,0,0},
{1,2,3,4,5,6,0,0},
{0,1,2,3,4,5,6,0},
{7,0,0,0,0,0,0,0},
{0,7,0,0,0,0,0,0},
{1,7,0,0,0,0,0,0},
{0,1,7,0,0,0,0,0},
{2,7,0,0,0,0,0,0},
{0,2,7,0,0,0,0,0},
{1,2,7,0,0,0,0,0},
{0,1,2,7,0,0,0,0},
{3,7,0,0,0,0,0,0},
{0,3,7,0,0,0,0,0},
{1,3,7,0,0,0,0,0},
{0,1,3,7,0,0,0,0},
{2,3,7,0,0,0,0,0},
{0,2,3,7,0,0,0,0},
{1,2,3,7,0,0,0,0},
{0,1,2,3,7,0,0,0},
{4,7,0,0,0,0,0,0},
{0,4,7,0,0,0,0,0},
{1,4,7,0,0,0,0,0},
{0,1,4,7,0,0,0,0},
{2,4,7,0,0,0,0,0},
{0,2,4,7,0,0,0,0},
{1,2,4,7,0,0,0,0},
{0,1,2,4,7,0,0,0},
{3,4,7,0,0,0,0,0},
{0,3,4,7,0,0,0,0},
{1,3,4,7,0,0,0,0},
{0,1,3,4,7,0,0,0},
{2,3,4,7,0,0,0,0},
{0,2,3,4,7,0,0,0},
{1,2,3,4,7,0,0,0},
{0,1,2,3,4,7,0,0},
{5,7,0,0,0,0,0,0},
{0,5,7,0,0,0,0,0},
{1,5,7,0,0,0,0,0},
{0,1,5,7,0,0,0,0},
{2,5,7,0,0,0,0,0},
{0,2,5,7,0,0,0,0},
{1,2,5,7,0,0,0,0},
{0,1,2,5,7,0,0,0},
{3,5,7,0,0,0,0,0},
{0,3,5,7,0,0,0,0},
{1,3,5,7,0,0,0,0},
{0,1,3,5,7,0,0,0},
{2,3,5,7,0,0,0,0},
{0,2,3,5,7,0,0,0},
{1,2,3,5,7,0,0,0},
{0,1,2,3,5,7,0,0},
{4,5,7,0,0,0,0,0},
{0,4,5,7,0,0,0,0},
{1,4,5,7,0,0,0,0},
{0,1,4,5,7,0,0,0},
{2,4,5,7,0,0,0,0},
{0,2,4,5,7,0,0,0},
{1,2,4,5,7,0,0,0},
{0,1,2,4,5,7,0,0},
{3,4,5,7,0,0,0,0},
{0,3,4,5,7,0,0,0},
{1,3,4,5,7,0,0,0},
{0,1,3,4,5,7,0,0},
{2,3,4,5,7,0,0,0},
{0,2,3,4,5,7,0,0},
{1,2,3,4,5,7,0,0},
{0,1,2,3,4,5,7,0},
{6,7,0,0,0,0,0,0},
{0,6,7,0,0,0,0,0},
{1,6,7,0,0,0,0,0},
{0,1,6,7,0,0,0,0},
{2,6,7,0,0,0,0,0},
{0,2,6,7,0,0,0,0},
{1,2,6,7,0,0,0,0},
{0,1,2,6,7,0,0,0},
{3,6,7,0,0,0,0,0},
{0,3,6,7,0,0,0,0},
{1,3,6,7,0,0,0,0},
{0,1,3,6,7,0,0,0},
{2,3,6,7,0,0,0,0},
{0,2,3,6,7,0,0,0},
{1,2,3,6,7,0,0,0},
{0,1,2,3,6,7,0,0},
{4,6,7,0,0,0,0,0},
{0,4,6,7,0,0,0,0},
{1,4,6,7,0,0,0,0},
{0,1,4,6,7,0,0,0},
{2,4,6,7,0,0,0,0},
{0,2,4,6,7,0,0,0},
{1,2,4,6,7,0,0,0},
{0,1,2,4,6,7,0,0},
{3,4,6,7,0,0,0,0},
{0,3,4,6,7,0,0,0},
{1,3,4,6,7,0,0,0},
{0,1,3,4,6,7,0,0},
{2,3,4,6,7,0,0,0},
{0,2,3,4,6,7,0,0},
{1,2,3,4,6,7,0,0},
{0,1,2,3,4,6,7,0},
{5,6,7,0,0,0,0,0},
{0,5,6,7,0,0,0,0},
{1,5,6,7,0,0,0,0},
{0,1,5,6,7,0,0,0},
{2,5,6,7,0,0,0,0},
{0,2,5,6,7,0,0,0},
{1,2,5,6,7,0,0,0},
{0,1,2,5,6,7,0,0},
{3,5,6,7,0,0,0,0},
{0,3,5,6,7,0,0,0},
{1,3,5,6,7,0,0,0},
{0,1,3,5,6,7,0,0},
{2,3,5,6,7,0,0,0},
{0,2,3,5,6,7,0,0},
{1,2,3,5,6,7,0,0},
{0,1,2,3,5,6,7,0},
{4,5,6,7,0,0,0,0},
{0,4,5,6,7,0,0,0},
{1,4,5,6,7,0,0,0},
{0,1,4,5,6,7,0,0},
{2,4,5,6,7,0,0,0},
{0,2,4,5,6,7,0,0},
{1,2,4,5,6,7,0,0},
{0,1,2,4,5,6,7,0},
{3,4,5,6,7,0,0,0},
{0,3,4,5,6,7,0,0},
{1,3,4,5,6,7,0,0},
{0,1,3,4,5,6,7,0},
{2,3,4,5,6,7,0,0},
{0,2,3,4,5,6,7,0},
{1,2,3,4,5,6,7,0},
{0,1,2,3,4,5,6,7}
};
static const uint8_t napa_edge_cnt_lut[256] = {0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4,1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,4,5,5,6,5,6,6,7,5,6,6,7,6,7,7,8};

__attribute__((target("popcnt"))) static NAPA_NOINLINE int label_row_pair_fallback_x86(
    const label_context *ctx, int lw, int lh, int factor, int y, int n,
    const uint64_t *up, const uint64_t *top, const uint64_t *bot, int words,
    const row_link *prank, row_link *rank, uint64_t *mask, int32_t *prefix,
    uint64_t *tmask, int32_t *tprefix, uint64_t *junction) {
    napa_run *R = ctx->runs;
    int32_t *P = ctx->parent;
    const int start = n;
    if (prank) boundary_windows(ctx, lw, lh, factor, up, top, words, y, junction);
    index_edges(top, top, words, tmask, tprefix, 1);
    n = runs_from_edges(tmask, lw, words, y, R, n);
    for (int c = start; c < n; c++)
        P[c] = prank ? join_above(ctx, c, c, &prank, junction) : c;
    const int mid = n;
    index_edges(bot, bot, words, mask, prefix, 1);
    n = runs_from_edges(mask, lw, words, y + 1, R, n);
    for (int b = mid; b < n; b++) {
        label_indexed_run(ctx, lw, lh, factor, b, start, tmask, tprefix, 0, 1);
        rank[b - mid] = (row_link){R[b].x0, R[b].x1, P[b]};
    }
    rank[n - mid] = (row_link){UINT16_MAX, UINT16_MAX, 0};
    return n;
}

__attribute__((target("popcnt"))) static NAPA_NOINLINE int index_pair_x86_both(
    const label_context *ctx, int lw, int lh, int factor, const uint64_t *up,
    const uint64_t *top, const uint64_t *bot, int words, int y,
    uint16_t *edges, uint64_t *ft, uint64_t *fb,
    uint64_t *junction, uint64_t *mask, int32_t *prefix, int *top_runs) {
    uint64_t carry = 0, ct = 0, cb = 0;
    int count = 0, n_top = 0, boundary = 0;
    const __m128i v8 = _mm_set1_epi16(8);
    for (int w = 0; w < words; w++) {
        const uint64_t t = top[w], b = bot[w], x = t | b;
        if (!x) {
            if (carry) {
                edges[count++] = (uint16_t)(64 * w);
                mask[w] = 1;
            } else {
                mask[w] = 0;
            }
            prefix[w] = count;
            ft[w] = ct;
            n_top += (int)ct;
            fb[w] = cb;
            carry = ct = cb = 0;
            if (!(boundary & 2)) {
                boundary = (int)(up[w] >> 63);
                junction[w] = 0;
            } else {
                junction[w] = boundary_word(ctx, lw, lh, factor, up, top, w, y, &boundary);
            }
            continue;
        }
        const uint64_t diff = t ^ b;
        if (diff) {
            uint64_t diagonal = diff & (diff >> 1) & (t ^ (t >> 1));
            if ((int64_t)diff < 0) {
                const uint64_t t1 = top[w + 1] & 1, b1 = bot[w + 1] & 1;
                diagonal |= ((t1 ^ b1) & ((t >> 63) ^ t1)) << 63;
            }
            if (diagonal) {
                const uint64_t tp = t << 1 | (w ? top[w - 1] >> 63 : 0), t2 = t >> 2 | top[w + 1] << 62;
                const uint64_t bp = b << 1 | (w ? bot[w - 1] >> 63 : 0), b2 = b >> 2 | bot[w + 1] << 62;
                for (uint64_t d = diagonal & ((t & tp & b2) | (b & bp & t2)); d; d &= d - 1) {
                    const int at = 64 * w + napa_ctz64(d);
                    if (separate_bit_contact(ctx, lw, lh, factor, top, bot, at, y + 1, (int)(t >> (at & 63)) & 1)) return -1;
                }
            }
        }
        const uint64_t e = x ^ (x << 1 | carry);
        carry = x >> 63;
        mask[w] = e;
        if (e) {
            uint16_t *out = edges + count;
            __m128i vbase = _mm_set1_epi16((short)(64 * w));
            if ((uint32_t)e) {
                uint32_t lo = (uint32_t)e;
                for (int j = 0; j < 4; j++, lo >>= 8, vbase = _mm_add_epi16(vbase, v8)) {
                    const unsigned byte = lo & 0xffu;
                    _mm_storeu_si128((__m128i *)out, _mm_add_epi16(_mm_loadu_si128((const __m128i *)napa_edge_pos16_lut[byte]), vbase));
                    out += napa_edge_cnt_lut[byte];
                }
            } else {
                vbase = _mm_add_epi16(vbase, _mm_set1_epi16(32));
            }
            if (e >> 32) {
                uint32_t hi = (uint32_t)(e >> 32);
                for (int j = 0; j < 4; j++, hi >>= 8, vbase = _mm_add_epi16(vbase, v8)) {
                    const unsigned byte = hi & 0xffu;
                    _mm_storeu_si128((__m128i *)out, _mm_add_epi16(_mm_loadu_si128((const __m128i *)napa_edge_pos16_lut[byte]), vbase));
                    out += napa_edge_cnt_lut[byte];
                }
            }
            count = (int)(out - edges);
        }
        prefix[w] = count;
        uint64_t sum = x + t, v = sum + ct;
        ct = (uint64_t)((sum < x) | (v < sum));
        ft[w] = v & ~x;
        n_top += __builtin_popcountll(ft[w]);
        sum = x + b, v = sum + cb;
        cb = (uint64_t)((sum < x) | (v < sum));
        fb[w] = v & ~x;
        junction[w] = boundary_word(ctx, lw, lh, factor, up, top, w, y, &boundary);
    }
    mask[words] = 0;
    prefix[words] = count;
    ft[words] = ct, fb[words] = cb;
    junction[words] = 0;
    *top_runs = n_top + (int)ct;
    return count;
}

__attribute__((target("popcnt"))) static NAPA_NOINLINE int label_row_pair_x86(
    const label_context *ctx, int lw, int lh, int factor, int y, int has_bottom, int n,
    const row_link *prank, row_link *rank,
    uint64_t *mask, int32_t *prefix,
    const uint64_t *pmask, const int32_t *pprefix,
    uint64_t *scratch[3], int32_t *tprefix) {
    napa_run *R = ctx->runs;
    int32_t *P = ctx->parent;
    const int words = (lw + 63) / 64, stride = words + 1;
    const uint64_t *top = ctx->level_bits + (size_t)y * stride, *bot = top + stride;
    const uint64_t *up = prank ? top - stride : NULL;
    uint64_t *junction = ctx->scratch->row_bits, *ft = scratch[0], *fb = scratch[1];
    uint16_t *edge = ctx->scratch->row_edges;
    int top_runs;
    int ne;
    if (has_bottom && up) {
        ne = index_pair_x86_both(ctx, lw, lh, factor, up, top, bot, words, y, edge, ft, fb, junction, mask, prefix, &top_runs);
    } else {
        ne = index_pair(ctx, lw, lh, factor, up, top, bot, has_bottom, words, y, edge, ft, fb, junction, &top_runs, 1);
        if (ne >= 0) index_edges(top, has_bottom ? bot : top, words, mask, prefix, 1);
    }
    if (ne < 0) {
        return label_row_pair_fallback_x86(ctx, lw, lh, factor, y, n, up, top, bot, words,
                                           prank, rank, mask, prefix, scratch[2], tprefix, junction);
    }
    const row_link *above = prank;
    int bottom_slot = n + top_runs;
    if (ne & 1) edge[ne++] = (uint16_t)lw;
    const uint16_t y16 = (uint16_t)y;
    const uint64_t y_high = (uint64_t)y16 << 32;
    const uint64_t y_top_high = y_high | (UINT64_C(1) << 48);
    if (!prank) {
        for (int k = 0; k < ne; k += 2) {
            uint32_t pair_e;
            memcpy(&pair_e, edge + k, 4);
            const uint32_t span = pair_e - 0x00010000u;
            const int end = (int)(pair_e >> 16);
            const int top_bit = (int)((ft[end >> 6] >> (end & 63)) & 1);
            const int bottom_bit = (int)((fb[end >> 6] >> (end & 63)) & 1);
            const int id = top_bit ? n++ : bottom_slot++;
            const uint64_t r64 = (uint64_t)span | y_high | ((uint64_t)(top_bit | (bottom_bit << 1)) << 48);
            const uint64_t lk64 = (uint64_t)span | ((uint64_t)(uint32_t)id << 32);
            memcpy(&R[id], &r64, 8);
            P[id] = id;
            memcpy(&rank[k >> 1], &lk64, 8);
        }
    } else {
        for (int k = 0; k < ne; k += 2) {
            uint32_t pair_e;
            memcpy(&pair_e, edge + k, 4);
            const uint32_t span = pair_e - 0x00010000u;
            const int x0 = (int)(pair_e & 0xffffu), end = (int)(pair_e >> 16);
            const int top_bit = (int)((ft[end >> 6] >> (end & 63)) & 1);
            const int bottom_bit = (int)((fb[end >> 6] >> (end & 63)) & 1);
            if (!top_bit) {
                const int id = bottom_slot++;
                const uint64_t r64 = (uint64_t)span | y_high | ((uint64_t)bottom_bit << 49);
                const uint64_t lk64 = (uint64_t)span | ((uint64_t)(uint32_t)id << 32);
                memcpy(&R[id], &r64, 8);
                P[id] = id;
                memcpy(&rank[k >> 1], &lk64, 8);
                continue;
            }
            const int id = n++;
            const uint64_t r64 = (uint64_t)span | y_top_high | ((uint64_t)bottom_bit << 49);
            memcpy(&R[id], &r64, 8);
            int parent = id;
            if (bits_any(junction, x0, end)) {
                const row_link *link = above + (edges_before(pmask, pprefix, x0, 1) >> 1);
                if (link[1].x0 > end) {
                    parent = link->parent;
                } else {
                    const int x1 = end - 1;
                    const row_link *cur = link;
                    for (; cur->x0 <= end; cur++) {
                        if (cur->parent == parent) continue;
                        int lo = cur->x0 > x0 ? cur->x0 : x0;
                        int hi = (cur->x1 < x1 ? cur->x1 : x1) + 1;
                        if (!bits_any(junction, lo, hi)) continue;
                        if (parent == id) parent = cur->parent;
                        else union_roots(P, parent, cur->parent);
                    }
                }
            }
            P[id] = parent;
            const uint64_t lk64 = (uint64_t)span | ((uint64_t)(uint32_t)parent << 32);
            memcpy(&rank[k >> 1], &lk64, 8);
        }
    }
    rank[ne >> 1] = (row_link){UINT16_MAX, UINT16_MAX, 0};
    return bottom_slot;
}

#if !defined(_MSC_VER)
__attribute__((target("popcnt,bmi2"))) static NAPA_NOINLINE int index_pair_x86_both_bmi2(
    const label_context *ctx, int lw, int lh, int factor, const uint64_t *up,
    const uint64_t *top, const uint64_t *bot, int words, int y,
    uint16_t *edges, uint64_t *ft, uint64_t *fb,
    uint64_t *junction, uint64_t *mask, int32_t *prefix, int *top_runs) {
    uint64_t carry = 0, ct = 0, cb = 0;
    int count = 0, n_top = 0, boundary = 0;
    const __m128i v8 = _mm_set1_epi16(8);
    for (int w = 0; w < words; w++) {
        const uint64_t t = top[w], b = bot[w], x = t | b;
        if (!x) {
            if (carry) {
                edges[count++] = (uint16_t)(64 * w);
                mask[w] = 1;
            } else {
                mask[w] = 0;
            }
            prefix[w] = count;
            ft[w] = ct;
            n_top += (int)ct;
            fb[w] = cb;
            carry = ct = cb = 0;
            if (!(boundary & 2)) {
                boundary = (int)(up[w] >> 63);
                junction[w] = 0;
            } else {
                junction[w] = boundary_word(ctx, lw, lh, factor, up, top, w, y, &boundary);
            }
            continue;
        }
        const uint64_t diff = t ^ b;
        if (diff) {
            uint64_t diagonal = diff & (diff >> 1) & (t ^ (t >> 1));
            if ((int64_t)diff < 0) {
                const uint64_t t1 = top[w + 1] & 1, b1 = bot[w + 1] & 1;
                diagonal |= ((t1 ^ b1) & ((t >> 63) ^ t1)) << 63;
            }
            if (diagonal) {
                const uint64_t tp = t << 1 | (w ? top[w - 1] >> 63 : 0), t2 = t >> 2 | top[w + 1] << 62;
                const uint64_t bp = b << 1 | (w ? bot[w - 1] >> 63 : 0), b2 = b >> 2 | bot[w + 1] << 62;
                for (uint64_t d = diagonal & ((t & tp & b2) | (b & bp & t2)); d; d &= d - 1) {
                    const int at = 64 * w + napa_ctz64(d);
                    if (separate_bit_contact(ctx, lw, lh, factor, top, bot, at, y + 1, (int)(t >> (at & 63)) & 1)) return -1;
                }
            }
        }
        const uint64_t e = x ^ (x << 1 | carry);
        carry = x >> 63;
        mask[w] = e;
        if (e) {
            uint16_t *out = edges + count;
            __m128i vbase = _mm_set1_epi16((short)(64 * w));
            if ((uint32_t)e) {
                uint32_t lo = (uint32_t)e;
                for (int j = 0; j < 4; j++, lo >>= 8, vbase = _mm_add_epi16(vbase, v8)) {
                    const unsigned byte = lo & 0xffu;
                    _mm_storeu_si128((__m128i *)out, _mm_add_epi16(_mm_loadu_si128((const __m128i *)napa_edge_pos16_lut[byte]), vbase));
                    out += napa_edge_cnt_lut[byte];
                }
            } else {
                vbase = _mm_add_epi16(vbase, _mm_set1_epi16(32));
            }
            if (e >> 32) {
                uint32_t hi = (uint32_t)(e >> 32);
                for (int j = 0; j < 4; j++, hi >>= 8, vbase = _mm_add_epi16(vbase, v8)) {
                    const unsigned byte = hi & 0xffu;
                    _mm_storeu_si128((__m128i *)out, _mm_add_epi16(_mm_loadu_si128((const __m128i *)napa_edge_pos16_lut[byte]), vbase));
                    out += napa_edge_cnt_lut[byte];
                }
            }
            count = (int)(out - edges);
        }
        prefix[w] = count;
        uint64_t sum = x + t, v = sum + ct;
        ct = (uint64_t)((sum < x) | (v < sum));
        ft[w] = v & ~x;
        n_top += __builtin_popcountll(ft[w]);
        sum = x + b, v = sum + cb;
        cb = (uint64_t)((sum < x) | (v < sum));
        fb[w] = v & ~x;
        junction[w] = boundary_word(ctx, lw, lh, factor, up, top, w, y, &boundary);
    }
    mask[words] = 0;
    prefix[words] = count;
    ft[words] = ct, fb[words] = cb;
    junction[words] = 0;
    *top_runs = n_top + (int)ct;
    return count;
}

__attribute__((target("popcnt,bmi2"))) static NAPA_NOINLINE int label_row_pair_x86_bmi2(
    const label_context *ctx, int lw, int lh, int factor, int y, int has_bottom, int n,
    const row_link *prank, row_link *rank,
    uint64_t *mask, int32_t *prefix,
    const uint64_t *pmask, const int32_t *pprefix,
    uint64_t *scratch[3], int32_t *tprefix) {
    napa_run *R = ctx->runs;
    int32_t *P = ctx->parent;
    const int words = (lw + 63) / 64, stride = words + 1;
    const uint64_t *top = ctx->level_bits + (size_t)y * stride, *bot = top + stride;
    const uint64_t *up = prank ? top - stride : NULL;
    uint64_t *junction = ctx->scratch->row_bits, *ft = scratch[0], *fb = scratch[1];
    uint16_t *edge = ctx->scratch->row_edges;
    int top_runs;
    int ne;
    if (has_bottom && up) {
        ne = index_pair_x86_both_bmi2(ctx, lw, lh, factor, up, top, bot, words, y, edge, ft, fb, junction, mask, prefix, &top_runs);
    } else {
        ne = index_pair(ctx, lw, lh, factor, up, top, bot, has_bottom, words, y, edge, ft, fb, junction, &top_runs, 1);
        if (ne >= 0) index_edges(top, has_bottom ? bot : top, words, mask, prefix, 1);
    }
    if (ne < 0) {
        return label_row_pair_fallback_x86(ctx, lw, lh, factor, y, n, up, top, bot, words,
                                           prank, rank, mask, prefix, scratch[2], tprefix, junction);
    }
    const row_link *above = prank;
    int bottom_slot = n + top_runs;
    if (ne & 1) edge[ne++] = (uint16_t)lw;
    const uint16_t y16 = (uint16_t)y;
    const uint64_t y_high = (uint64_t)y16 << 32;
    const uint64_t y_top_high = y_high | (UINT64_C(1) << 48);
    if (!prank) {
        for (int k = 0; k < ne; k += 2) {
            uint32_t pair_e;
            memcpy(&pair_e, edge + k, 4);
            const uint32_t span = pair_e - 0x00010000u;
            const int end = (int)(pair_e >> 16);
            const int top_bit = (int)((ft[end >> 6] >> (end & 63)) & 1);
            const int bottom_bit = (int)((fb[end >> 6] >> (end & 63)) & 1);
            const int id = top_bit ? n++ : bottom_slot++;
            const uint64_t r64 = (uint64_t)span | y_high | ((uint64_t)(top_bit | (bottom_bit << 1)) << 48);
            const uint64_t lk64 = (uint64_t)span | ((uint64_t)(uint32_t)id << 32);
            memcpy(&R[id], &r64, 8);
            P[id] = id;
            memcpy(&rank[k >> 1], &lk64, 8);
        }
    } else {
        for (int k = 0; k < ne; k += 2) {
            uint32_t pair_e;
            memcpy(&pair_e, edge + k, 4);
            const uint32_t span = pair_e - 0x00010000u;
            const int x0 = (int)(pair_e & 0xffffu), end = (int)(pair_e >> 16);
            const int top_bit = (int)((ft[end >> 6] >> (end & 63)) & 1);
            const int bottom_bit = (int)((fb[end >> 6] >> (end & 63)) & 1);
            if (!top_bit) {
                const int id = bottom_slot++;
                const uint64_t r64 = (uint64_t)span | y_high | ((uint64_t)bottom_bit << 49);
                const uint64_t lk64 = (uint64_t)span | ((uint64_t)(uint32_t)id << 32);
                memcpy(&R[id], &r64, 8);
                P[id] = id;
                memcpy(&rank[k >> 1], &lk64, 8);
                continue;
            }
            const int id = n++;
            const uint64_t r64 = (uint64_t)span | y_top_high | ((uint64_t)bottom_bit << 49);
            memcpy(&R[id], &r64, 8);
            int parent = id;
            if (bits_any(junction, x0, end)) {
                const row_link *link = above + (edges_before(pmask, pprefix, x0, 1) >> 1);
                if (link[1].x0 > end) {
                    parent = link->parent;
                } else {
                    const int x1 = end - 1;
                    const row_link *cur = link;
                    for (; cur->x0 <= end; cur++) {
                        if (cur->parent == parent) continue;
                        int lo = cur->x0 > x0 ? cur->x0 : x0;
                        int hi = (cur->x1 < x1 ? cur->x1 : x1) + 1;
                        if (!bits_any(junction, lo, hi)) continue;
                        if (parent == id) parent = cur->parent;
                        else union_roots(P, parent, cur->parent);
                    }
                }
            }
            P[id] = parent;
            const uint64_t lk64 = (uint64_t)span | ((uint64_t)(uint32_t)parent << 32);
            memcpy(&rank[k >> 1], &lk64, 8);
        }
    }
    rank[ne >> 1] = (row_link){UINT16_MAX, UINT16_MAX, 0};
    return bottom_slot;
}
#endif
#endif

/* Join the first pair of a band (threshold_banded), whose runs are c..end - 1 and whose top row y is even, to
 * the pair above it (top row y - 2), the last of the band before, whose runs end at c. That pair's touchable
 * runs and their edges are rebuilt from the dark bits, and each run of the band's first pair that is dark in
 * row y joins them as label_row_pair would have: through join_above, with the same windows. */
static void join_band_pairs(const label_context *ctx, int lw, int lh, int factor, int y, int c, int end) {
    uint64_t mask[INDEX_WORDS];
    int32_t prefix[INDEX_WORDS];
    const napa_run *R = ctx->runs;
    const int words = (lw + 63) / 64, stride = words + 1;
    int above = c;
    while (above > 0 && R[above - 1].y >= y - 2) above--;
    if (above == c || c == end || R[c].y != y || !(R[c].rows & 1)) return; /* nothing labelled to join on one side */
    const uint64_t *top = ctx->level_bits + (size_t)(y - 2) * stride, *bot = top + stride;
    /* A pair kept as single rows stores its bottom row's runs last; they are its touchable runs. */
    const int single = R[c - 1].y == y - 1;
    row_link *prank = ctx->scratch->pair_rank;
    index_edges(single ? bot : top, bot, words, mask, prefix, 0);
    for (int a = above; a < c; a++) {
        if (single && R[a].y != y - 1) continue;
        const int rank = edges_before(mask, prefix, R[a].x0, 0) >> 1;
        prank[rank] = (row_link){R[a].x0, R[a].x1, ctx->parent[a]};
    }
    prank[(prefix[words] + 1) / 2] = (row_link){UINT16_MAX, UINT16_MAX, 0};
    const row_link *cursor = prank;
    boundary_windows(ctx, lw, lh, factor, bot, bot + stride, words, y, ctx->scratch->row_bits);
    for (; c < end && R[c].y == y && (R[c].rows & 1); c++)
        ctx->parent[c] = join_above(ctx, c, ctx->parent[c], &cursor, ctx->scratch->row_bits);
}

/* Join the first row y of a band (threshold_banded) of shadow labelling, whose runs are c..end - 1, to row
 * y - 1, the last of the band before, whose runs end at c, as label_indexed_run would have: for each run, left
 * is the first run above whose end reaches its left neighbour, right the first that starts past its right
 * one. Shadow labelling keeps corner contacts, so every run in left..right - 1 joins. */
static void join_band_rows(const label_context *ctx, int y, int c, int end) {
    const napa_run *R = ctx->runs;
    int32_t *P = ctx->parent;
    const int first = c; /* the band's first run: row y - 1's runs end here */
    int above = first;
    while (above > 0 && R[above - 1].y == y - 1) above--;
    if (above == first) return; /* nothing labelled in row y - 1 */
    int left = above, right = above;
    for (; c < end && R[c].y == y; c++) {
        while (left < first && R[left].x1 + 1 < R[c].x0) left++;
        if (right < left) right = left;
        while (right < first && R[right].x0 <= R[c].x1 + 1) right++;
        for (int a = left; a < right; a++) union_roots(P, a, c);
    }
}

/* Threshold the level and label its dark samples as runs joined by union-find. Adjacent-row runs
 * connect within one sample, except supported filled-corner contacts in ordinary detection. Returns
 * the run count, or -1 when out of memory. Optional splitting defers the remaining corner contacts
 * (split 1), or also one-sample necks (split 2), in contacts for split_pieces. */
/* Works over tile rows [ty0, ty1) of the level. Tile extrema come from level_extrema_in when saved; otherwise they are
 * computed one tile row ahead. The previous, current, and next rows live in a four-row ring starting at base. */
#ifdef NAPA_SSE2
/* Bytes whose absolute difference is at most limit. */
static inline __m128i sse2_close_bytes(__m128i a, __m128i b, __m128i limit) {
    __m128i diff = _mm_sub_epi8(_mm_max_epu8(a, b), _mm_min_epu8(a, b));
    return _mm_cmpeq_epi8(_mm_min_epu8(diff, limit), diff);
}
#endif
/* Count disjoint horizontal and vertical pairs with |delta| <= delta_lim in each 4x4 tile of tile row ty (at most 16
 * per tile), and total pair counts in tot[tx]. Called only when a boxed level has region floor > rescue_floor to tell
 * locally calm tags apart from extreme background noise or fine checkerboards. */
static NAPA_NOINLINE void tile_row_calm(const uint8_t *L, int lw, int lh, int ty, int tw, unsigned delta_lim,
                                        uint8_t *calm, uint8_t *tot) {
    const int y0 = ty * TILE;
    const int y1 = y0 + TILE < lh ? y0 + TILE : lh;
    const int h = y1 - y0, vpairs = h / 2;
    const unsigned span = 2u * delta_lim;
    int tx = 0;
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD) && \
    defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    if (h == 4 && delta_lim <= 255) {
        const uint8_t *row0 = L + (size_t)y0 * lw, *row1 = row0 + lw, *row2 = row1 + lw, *row3 = row2 + lw;
        const uint8x16_t vlim = vdupq_n_u8((uint8_t)delta_lim), vone = vdupq_n_u8(1);
        static const uint8_t tot4[4] = {16, 16, 16, 16};
        for (; tx + 4 <= tw && 4 * tx + 16 <= lw; tx += 4) {
            const int x = 4 * tx;
            uint8x16_t r0 = vld1q_u8(row0 + x), r1 = vld1q_u8(row1 + x);
            uint8x16_t r2 = vld1q_u8(row2 + x), r3 = vld1q_u8(row3 + x);
            uint8x16_t h01 = vandq_u8(vcleq_u8(vabdq_u8(vuzp1q_u8(r0, r1), vuzp2q_u8(r0, r1)), vlim), vone);
            uint8x16_t h23 = vandq_u8(vcleq_u8(vabdq_u8(vuzp1q_u8(r2, r3), vuzp2q_u8(r2, r3)), vlim), vone);
            uint8x8_t hsum = vadd_u8(vadd_u8(vget_low_u8(h01), vget_high_u8(h01)),
                                     vadd_u8(vget_low_u8(h23), vget_high_u8(h23)));
            hsum = vpadd_u8(hsum, hsum);
            uint8x16_t v01 = vandq_u8(vcleq_u8(vabdq_u8(r0, r1), vlim), vone);
            uint8x16_t v23 = vandq_u8(vcleq_u8(vabdq_u8(r2, r3), vlim), vone);
            uint8x16_t vs8 = vpaddq_u8(vaddq_u8(v01, v23), vdupq_n_u8(0));
            uint8x8_t vsum = vpadd_u8(vget_low_u8(vs8), vget_low_u8(vs8));
            uint32_t out4 = vget_lane_u32(vreinterpret_u32_u8(vadd_u8(hsum, vsum)), 0);
            memcpy(calm + tx, &out4, 4);
            memcpy(tot + tx, tot4, 4);
        }
    }
#elif defined(NAPA_SSE2)
    if (h == 4 && delta_lim <= 255) {
        const __m128i limit = _mm_set1_epi8((char)delta_lim);
        const __m128i low_byte = _mm_set1_epi16(255), one = _mm_set1_epi16(1);
        const __m128i zero = _mm_setzero_si128();
        const uint8_t *row = L + (size_t)y0 * lw;
        for (; 4 * tx + 16 <= lw; tx += 4) {
            __m128i a = _mm_loadu_si128((const __m128i *)(row + 4 * tx));
            __m128i b = _mm_loadu_si128((const __m128i *)(row + 4 * tx + lw));
            __m128i c = _mm_loadu_si128((const __m128i *)(row + 4 * tx + 2 * lw));
            __m128i d = _mm_loadu_si128((const __m128i *)(row + 4 * tx + 3 * lw));
            /* Each match is -1. Keep horizontal matches only at the even byte in each pair. */
            __m128i ab = _mm_add_epi8(sse2_close_bytes(a, _mm_srli_epi16(a, 8), limit),
                                      sse2_close_bytes(b, _mm_srli_epi16(b, 8), limit));
            __m128i cd = _mm_add_epi8(sse2_close_bytes(c, _mm_srli_epi16(c, 8), limit),
                                      sse2_close_bytes(d, _mm_srli_epi16(d, 8), limit));
            __m128i horizontal = _mm_and_si128(_mm_add_epi8(ab, cd), low_byte);
            __m128i vertical = _mm_add_epi8(sse2_close_bytes(a, b, limit), sse2_close_bytes(c, d, limit));
            __m128i counts = _mm_sub_epi8(zero, _mm_add_epi8(horizontal, vertical));
            __m128i pairs = _mm_add_epi16(_mm_and_si128(counts, low_byte), _mm_srli_epi16(counts, 8));
            __m128i tiles = _mm_madd_epi16(pairs, one);
            tiles = _mm_packus_epi16(_mm_packs_epi32(tiles, zero), zero);
            int sums = _mm_cvtsi128_si32(tiles);
            memcpy(calm + tx, &sums, 4);
            memset(tot + tx, 16, 4);
        }
    }
#endif
    for (; tx < tw; tx++) {
        const int x0 = tx * TILE;
        const int x1 = x0 + TILE < lw ? x0 + TILE : lw;
        const int w = x1 - x0, hpairs = w / 2;
        unsigned c = 0;
        for (int y = y0; y < y1; y++) {
            const uint8_t *row = L + (size_t)y * lw + x0;
            for (int k = 0; k < hpairs; k++) {
                const int d = row[2 * k + 1] - row[2 * k];
                c += (unsigned)(d + (int)delta_lim) <= span;
            }
        }
        for (int k = 0; k < vpairs; k++) {
            const uint8_t *a = L + (size_t)(y0 + 2 * k) * lw + x0;
            const uint8_t *b = a + lw;
            for (int x = 0; x < w; x++) {
                const int d = b[x] - a[x];
                c += (unsigned)(d + (int)delta_lim) <= span;
            }
        }
        calm[tx] = (uint8_t)c;
        tot[tx] = (uint8_t)(h * hpairs + vpairs * w);
    }
}

/* Rescue tiles in tile row ty suppressed by a boxed region floor > rescue_floor when their 3x3 tile neighbourhood
 * is locally calm (at least a quarter of its disjoint H+V pairs have |delta| <= delta_lim, corresponding to Q1 <= delta_lim
 * and local floor <= 64). Pure Gaussian noise at sigma >= 30 and fine checkerboards fail this test; clean tags pass it. */
static NAPA_NOINLINE int rescue_calm_tiles(const uint8_t *L, int lw, int lh, int ty, int tw, int th,
                                           int shadow, int half, uint8_t contrast_min, uint8_t rescue_floor, unsigned delta_lim,
                                           const uint8_t *nlo, const uint8_t *nhi, uint8_t *fl, uint8_t *tt,
                                           uint8_t *calm_ring, uint8_t *tot_ring, int *calm_valid) {
    const int r_lo = ty > 0 ? ty - 1 : 0;
    const int r_hi = ty + 1 < th ? ty + 1 : th - 1;
    for (int r = r_lo; r <= r_hi; r++) {
        if (calm_valid[r & 3] != r) {
            tile_row_calm(L, lw, lh, r, tw, delta_lim, calm_ring + (size_t)(r & 3) * tw, tot_ring + (size_t)(r & 3) * tw);
            calm_valid[r & 3] = r;
        }
    }
    const uint8_t *c0 = calm_ring + (size_t)(r_lo & 3) * tw;
    const uint8_t *c1 = calm_ring + (size_t)(ty & 3) * tw;
    const uint8_t *c2 = calm_ring + (size_t)(r_hi & 3) * tw;
    const uint8_t *t0 = tot_ring + (size_t)(r_lo & 3) * tw;
    const uint8_t *t1 = tot_ring + (size_t)(ty & 3) * tw;
    const uint8_t *t2 = tot_ring + (size_t)(r_hi & 3) * tw;
    const int same_up = r_lo == ty, same_dn = r_hi == ty;
    int rescued = 0;
    for (int tx = 0; tx < tw; tx++) {
        if ((!half && tt[tx]) || fl[tx] <= rescue_floor) continue;
        uint8_t l = nlo[tx + 1], h = nhi[tx + 1];
        l = nlo[tx] < l ? nlo[tx] : l;
        l = nlo[tx + 2] < l ? nlo[tx + 2] : l;
        h = nhi[tx] > h ? nhi[tx] : h;
        h = nhi[tx + 2] > h ? nhi[tx + 2] : h;
        const uint8_t c = (uint8_t)(h - l);
        if (!tt[tx] && (c < rescue_floor || c < contrast_min)) continue;
        const int x_lo = tx > 0 ? tx - 1 : 0, x_hi = tx + 1 < tw ? tx + 1 : tw - 1;
        unsigned cs = 0, ts = 0;
        for (int x = x_lo; x <= x_hi; x++) {
            cs += c1[x], ts += t1[x];
            if (!same_up) cs += c0[x], ts += t0[x];
            if (!same_dn) cs += c2[x], ts += t2[x];
        }
        if (ts >= 16 && cs * 4 >= ts) {
            if (!tt[tx]) tt[tx] = (uint8_t)(shadow ? l + ((c + 2) >> 2) : (l + h + 1) >> 1);
            fl[tx] = rescue_floor;
            rescued = 1;
        }
    }
    return rescued;
}

/* A 2x2 mixed difference cancels a constant, a ramp or an axis-aligned edge. Its
 * expected magnitude for independent Gaussian noise is sqrt(8/pi) times sigma.
 * The baseline admits about seven levels of noise on the print, the ceiling about 23. */
enum { QUIET_BASE_BUDGET = 11, QUIET_MAX_BUDGET = 36 };

static unsigned quiet_strip_sum(const uint8_t *a, const uint8_t *b) {
    unsigned sum = 0;
    for (int i = 0; i < 8; i += 2)
        sum += (unsigned)abs((a[i] - b[i]) - (a[i + 1] - b[i + 1]));
    return sum;
}

#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
static NAPA_FORCE_INLINE int16x8_t quiet_strip_pair(const uint8_t *a, const uint8_t *b) {
    const uint8x8x2_t top = vld2_u8(a), bottom = vld2_u8(b);
    const int16x8_t u = vreinterpretq_s16_u16(vsubl_u8(top.val[0], top.val[1]));
    const int16x8_t v = vreinterpretq_s16_u16(vsubl_u8(bottom.val[0], bottom.val[1]));
    return vabdq_s16(u, v);
}

static NAPA_FORCE_INLINE uint64x2_t quiet_pair_sums(int16x8_t sums) {
    return vpaddlq_u32(vpaddlq_u16(vreinterpretq_u16_s16(sums)));
}
#endif

#ifdef NAPA_SSE2
/* Four adjacent 8-pixel strips, four mixed differences per strip. */
static inline __m128i quiet_strip_four(const uint8_t *a, const uint8_t *b) {
    const __m128i low = _mm_set1_epi16(255), one = _mm_set1_epi16(1);
    __m128i sums[2];
    for (int j = 0; j < 2; j++) {
        __m128i t = _mm_loadu_si128((const __m128i *)(a + 16 * j));
        __m128i u = _mm_loadu_si128((const __m128i *)(b + 16 * j));
        __m128i even = _mm_sub_epi16(_mm_and_si128(t, low), _mm_and_si128(u, low));
        __m128i odd = _mm_sub_epi16(_mm_srli_epi16(t, 8), _mm_srli_epi16(u, 8));
        __m128i diff = _mm_sub_epi16(even, odd);
        sums[j] = _mm_madd_epi16(_mm_max_epi16(diff, _mm_sub_epi16(_mm_setzero_si128(), diff)), one);
    }
    return _mm_add_epi32(_mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(sums[0]), _mm_castsi128_ps(sums[1]),
                                                          _MM_SHUFFLE(2, 0, 2, 0))),
                         _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(sums[0]), _mm_castsi128_ps(sums[1]),
                                                          _MM_SHUFFLE(3, 1, 3, 1))));
}
#endif

/* A moderately noisy patch can support the 24 px activation threshold. The
 * 12 px threshold needs a quieter patch to avoid shrinking a faint border. */
enum { QUIET_TILE = 1, QUIET_HALF = 2 };

static unsigned quiet_strip_limit(unsigned budget) {
    return 4 * (budget + (budget + 2) / 4);
}

static uint8_t quiet_patch(unsigned first, unsigned total, unsigned strip_limit, unsigned patch_limit, unsigned half_budget) {
    if (first > strip_limit || total > patch_limit) return 0;
    if (first <= quiet_strip_limit(half_budget) && total <= 16 * half_budget)
        return QUIET_TILE | QUIET_HALF;
    return QUIET_TILE;
}

static NAPA_NOINLINE int native_quiet_row(const image_view *src, int ty, int tw, uint8_t *quiet, unsigned budget) {
    const unsigned strip_limit = quiet_strip_limit(budget), patch_limit = 16 * budget;
    /* The half-width neighbourhood covers a quarter of the area. Give it a
     * quarter of the extra noise allowance, leaving the baseline budget intact. */
    const unsigned half_budget = QUIET_BASE_BUDGET + (budget - QUIET_BASE_BUDGET) / 4;
    const int y = 8 * ty, whole = src->w / 8;
    memset(quiet, 0, (size_t)tw);
    if (y + 8 > src->h) return 0;
    const uint8_t *row = src->p + (size_t)y * src->stride;
    int any = 0, tx = 0;
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
    for (; tx + 2 <= whole; tx += 2) {
        const uint8_t *a = row + 8 * tx;
        int16x8_t sums = quiet_strip_pair(a, a + src->stride);
        const uint64x2_t first = quiet_pair_sums(sums);
        const unsigned left = (unsigned)vgetq_lane_u64(first, 0), right = (unsigned)vgetq_lane_u64(first, 1);
        if (left > strip_limit && right > strip_limit) continue;
        for (int j = 2; j < 8; j += 2) {
            const uint8_t *p = a + (size_t)j * src->stride;
            sums = vaddq_s16(sums, quiet_strip_pair(p, p + src->stride));
        }
        const uint64x2_t total = quiet_pair_sums(sums);
        quiet[tx] = quiet_patch(left, (unsigned)vgetq_lane_u64(total, 0), strip_limit, patch_limit, half_budget);
        quiet[tx + 1] = quiet_patch(right, (unsigned)vgetq_lane_u64(total, 1), strip_limit, patch_limit, half_budget);
        any |= quiet[tx] | quiet[tx + 1];
    }
#elif defined(NAPA_SSE2)
    const __m128i strip = _mm_set1_epi32((int)strip_limit), patch = _mm_set1_epi32((int)patch_limit);
    const __m128i half_strip = _mm_set1_epi32((int)quiet_strip_limit(half_budget));
    const __m128i half_patch = _mm_set1_epi32((int)(16 * half_budget));
    for (; tx + 4 <= whole; tx += 4) {
        const uint8_t *a = row + 8 * tx;
        __m128i first = quiet_strip_four(a, a + src->stride);
        __m128i loud = _mm_cmpgt_epi32(first, strip);
        if (_mm_movemask_epi8(loud) == 0xffff) continue;
        __m128i total = first;
        for (int j = 2; j < 8; j += 2) {
            const uint8_t *p = a + (size_t)j * src->stride;
            total = _mm_add_epi32(total, quiet_strip_four(p, p + src->stride));
        }
        loud = _mm_or_si128(loud, _mm_cmpgt_epi32(total, patch));
        __m128i half_loud = _mm_or_si128(_mm_cmpgt_epi32(first, half_strip), _mm_cmpgt_epi32(total, half_patch));
        __m128i flags = _mm_andnot_si128(loud, _mm_or_si128(_mm_set1_epi32(QUIET_TILE),
                                                _mm_andnot_si128(half_loud, _mm_set1_epi32(QUIET_HALF))));
        flags = _mm_packs_epi32(flags, flags);
        int result = _mm_cvtsi128_si32(_mm_packus_epi16(flags, flags));
        memcpy(quiet + tx, &result, 4);
        any |= result;
    }
#endif
    for (; tx < whole; tx++) {
        const uint8_t *a = row + 8 * tx;
        const unsigned first = quiet_strip_sum(a, a + src->stride);
        if (first > strip_limit) continue;
        unsigned sum = first;
        for (int j = 2; j < 8; j += 2) {
            const uint8_t *p = a + (size_t)j * src->stride;
            sum += quiet_strip_sum(p, p + src->stride);
        }
        quiet[tx] = quiet_patch(first, sum, strip_limit, patch_limit, half_budget);
        any |= quiet[tx];
    }
    return any;
}

/* Lower the floor only in the 3x3 threshold neighbourhood of a quiet native patch. */
static NAPA_NOINLINE int native_quiet_floors(const label_context *ctx, int ty, int tw, int th, uint8_t floor,
                                             const uint8_t *original, uint8_t *tiles, uint8_t *halves,
                                             int valid[4], int occupied[4]) {
    uint8_t *ring = ctx->scratch->calm;
    const int first = ty > 0 ? ty - 1 : ty, last = ty + 1 < th ? ty + 1 : ty;
    int any = 0;
    for (int r = first; r <= last; r++) {
        const int slot = r & 3;
        if (valid[slot] != r) {
            occupied[slot] = native_quiet_row(ctx->boxed_source, r, tw, ring + (size_t)slot * tw, ctx->quiet_budget);
            valid[slot] = r;
        }
        any |= occupied[slot];
    }
    if (!any) return 0;
    const uint8_t *up = ring + (size_t)(first & 3) * tw;
    const uint8_t *mid = ring + (size_t)(ty & 3) * tw;
    const uint8_t *dn = ring + (size_t)(last & 3) * tw;
    uint8_t *merged = ring + 4 * (size_t)tw;
    for (int x = 0; x < tw; x++) merged[x] = up[x] | mid[x] | dn[x];
    for (int x = 0; x < tw; x++) {
        const int left = x > 0 ? x - 1 : x, right = x + 1 < tw ? x + 1 : x;
        const uint8_t evidence = merged[left] | merged[x] | merged[right];
        tiles[x] = evidence & QUIET_TILE ? floor : original[x];
        halves[x] = evidence & QUIET_HALF ? floor : original[x];
    }
    return 1;
}

static NAPA_FORCE_INLINE int threshold_index_impl(const label_context *ctx, const label_contacts *contacts,
                                                  int lw, int lh, int factor, const int split, int shadow, const int hw,
                                                  int ty0, int ty1, int base) {
    const uint8_t *L = ctx->level;
    napa_run *R = ctx->runs;
    int32_t *P = ctx->parent;
    /* Run edges of the previous and current row (row pairs: also a fallback pair's top row). */
    uint64_t masks[3][INDEX_WORDS];
    int32_t prefixes[3][INDEX_WORDS];
    uint64_t flags[2][INDEX_WORDS]; /* row pairs: which rows each union run holds */
    uint64_t *pair_scratch[3] = {flags[0], flags[1], masks[2]};
    const int paired = !split && !shadow;
    int n = 0, prev_y = -2, prev_start = 0, prev_end = 0;
    if (contacts) *contacts->diag_n = *contacts->neck_n = 0;
    int tw = (lw + TILE - 1) / TILE;
    int th = (lh + TILE - 1) / TILE;
    uint8_t *vmin = ctx->scratch->row_min, *vmax = ctx->scratch->row_max, *trow = ctx->scratch->row_thr;

    /* 3x3 tile neighbourhood, separably and without branches so the loops vectorise: vertically
     * into a row padded by one tile at each end (repeating the edge tile), then horizontally. */
    uint8_t *nlo = ctx->scratch->nb_lo, *nhi = ctx->scratch->nb_hi, *fl = ctx->scratch->nb_f;
    const uint8_t contrast_min = ctx->level_contrast_min;
    /* A tile spans 4 * factor samples of the grid where the floors were measured. */
    int rows = ctx->floor_rows, cols = ctx->floor_cols;
    if (ctx->floor_uniform) memset(fl, ctx->floors[0], (size_t)tw);
    int floor_row = -1, calm_valid[4] = {-1, -1, -1, -1}, occupied[4] = {0};
    const uint8_t *saved = ctx->level_extrema_in;
    const size_t tile_count = (size_t)tw * th;
    if (saved) base = 0;
    const int row_mask = saved ? INT32_MAX : 3; /* saved planes are indexed by absolute row */
    const uint8_t *tile_min = saved ? saved : ctx->scratch->tile_min;
    const uint8_t *tile_max = saved ? saved + tile_count : ctx->scratch->tile_max;
    /* Half tiles (level_half): half row r's extrema live in ring rows r & 7, from the half row above the tile row to
     * the two of the tile row below, and each tile row's extrema are the pairs of its two half rows'. */
    const int half = ctx->level_half && !shadow, hw2 = (lw + 1) / 2, hh2 = (lh + 1) / 2;
    const size_t hs = (size_t)(lw / 2 + 67);
    uint8_t *const hmin = ctx->scratch->half, *const hmax = hmin + 8 * hs;
    if (half)
        for (int r = ty0 > 0 ? 2 * ty0 - 2 : 0; r < 2 * ty0 + 2 && r < hh2; r++)
            half_row_minmax(L, lw, lh, r, hmin + (r & 7) * hs, hmax + (r & 7) * hs);
    if (!saved)
        for (int r = ty0 > 0 ? ty0 - 1 : 0; r <= ty0 && r < th; r++) {
            const size_t offset = (size_t)((r - base) & 3) * tw;
            uint8_t *tmin = ctx->scratch->tile_min + offset, *tmax = ctx->scratch->tile_max + offset;
            if (half) {
                const int a = (2 * r) & 7, b = 2 * r + 1 < hh2 ? (2 * r + 1) & 7 : a;
                pair_extrema(hmin + a * hs, hmin + b * hs, hmax + a * hs, hmax + b * hs, hw2, tmin, tmax);
            } else tile_row_minmax(L, lw, lw, lh, r, tw, vmin, vmax, tmin, tmax);
        }
    for (int ty = ty0; ty < ty1; ty++) {
        const size_t next_slot = (size_t)((ty + 1 - base) & 3) * tw;
        uint8_t *tt = ctx->scratch->nb_t, *hthr = hmax + 8 * hs;
        if (ctx->contour_tiles) {
            tt = ctx->contour_tiles + (size_t)ty * tw;
            if (!paired) hthr = (uint8_t *)ctx->level_bits + (size_t)(2 * ty) * hs;
        }
        if (half && !saved && ty + 1 < th && 2 * ty + 3 < hh2) {
            const int a = (2 * ty + 2) & 7, b = (2 * ty + 3) & 7;
            uint8_t *tmin = ctx->scratch->tile_min + next_slot;
            uint8_t *tmax = ctx->scratch->tile_max + next_slot;
            tile_and_half_row_minmax(L, lw, lh, ty + 1, hmin + a * hs, hmax + a * hs, hmin + b * hs, hmax + b * hs,
                                     tmin, tmax);
        } else {
            if (half)
                for (int r = 2 * ty + 2; r < 2 * ty + 4 && r < hh2; r++)
                    half_row_minmax(L, lw, lh, r, hmin + (r & 7) * hs, hmax + (r & 7) * hs);
            if (!saved && ty + 1 < th) {
                uint8_t *tmin = ctx->scratch->tile_min + next_slot, *tmax = ctx->scratch->tile_max + next_slot;
                if (half) {
                    const int a = (2 * ty + 2) & 7, b = 2 * ty + 3 < hh2 ? (2 * ty + 3) & 7 : a;
                    pair_extrema(hmin + a * hs, hmin + b * hs, hmax + a * hs, hmax + b * hs, hw2, tmin, tmax);
                } else tile_row_minmax(L, lw, lw, lh, ty + 1, tw, vmin, vmax, tmin, tmax);
            }
        }
        int ry = ty * TILE * factor / NAPA_REGION;
        ry = ry < rows ? ry : rows - 1;
        if (!ctx->floor_uniform && ry != floor_row) {
            /* Each floor region covers a run of whole tiles: fill the row's floors run by run,
             * and only when the tile row enters a new region row. */
            const uint8_t *frow = ctx->floors + (size_t)ry * cols;
            floor_row = ry;
            for (int tx = 0; tx < tw;) {
                int rx = tx * TILE * factor / NAPA_REGION;
                int end = ((rx + 1) * NAPA_REGION + TILE * factor - 1) / (TILE * factor);
                if (end > tw || rx >= cols - 1) end = tw;
                memset(fl + tx, frow[rx < cols ? rx : cols - 1], (size_t)(end - tx));
                tx = end;
            }
        }
        const size_t up = (size_t)(((ty > 0 ? ty - 1 : ty) - base) & row_mask) * tw;
        const size_t mid = (size_t)((ty - base) & row_mask) * tw;
        const size_t dn = (size_t)(((ty + 1 < th ? ty + 1 : ty) - base) & row_mask) * tw;
        const uint8_t *lo_up = tile_min + up, *lo_mid = tile_min + mid, *lo_dn = tile_min + dn;
        const uint8_t *hi_up = tile_max + up, *hi_mid = tile_max + mid, *hi_dn = tile_max + dn;
        if (ctx->level_extrema_out && !saved) {
            const size_t at = (size_t)ty * tw;
            memcpy(ctx->level_extrema_out + at, lo_mid, (size_t)tw);
            memcpy(ctx->level_extrema_out + tile_count + at, hi_mid, (size_t)tw);
        }
        const uint8_t rfloor = ctx->rescue_floor ? ctx->rescue_floor : 255;
        int fl_dirty = 0;
        const uint8_t *tile_floors = fl, *half_floors = fl;
        if (ctx->boxed_source && native_quiet_floors(ctx, ty, tw, th, rfloor, fl, nlo, nhi, calm_valid, occupied)) {
            /* The plain boxed path can use the free neighbourhood scratch for its two floor rows. */
            tile_floors = nlo;
            half_floors = nhi;
        }
        uint8_t any = 0, high_floor = 0;
        if (!shadow) {
#ifdef NAPA_SSSE3_DISPATCH
            const unsigned flags_t = ctx->ssse3
                ? tile_row_threshold_plain_ssse3(lo_up, lo_mid, lo_dn, hi_up, hi_mid, hi_dn,
                                                 tile_floors, tt, tw, contrast_min, rfloor)
                : tile_row_threshold_plain(lo_up, lo_mid, lo_dn, hi_up, hi_mid, hi_dn,
                                           tile_floors, tt, tw, contrast_min, rfloor);
#else
            const unsigned flags_t = tile_row_threshold_plain(lo_up, lo_mid, lo_dn, hi_up, hi_mid, hi_dn,
                                                              tile_floors, tt, tw, contrast_min, rfloor);
#endif
            any = (uint8_t)(flags_t & 1u);
            high_floor = (uint8_t)((flags_t >> 1) & 1u);
        } else {
            min3_max3(nlo + 1, nhi + 1, lo_up, lo_mid, lo_dn, hi_up, hi_mid, hi_dn, tw);
            nlo[0] = nlo[1], nhi[0] = nhi[1], nlo[tw + 1] = nlo[tw], nhi[tw + 1] = nhi[tw];
            for (int tx = 0; tx < tw; tx++) {
                uint8_t l = nlo[tx + 1], h = nhi[tx + 1];
                l = nlo[tx] < l ? nlo[tx] : l;
                l = nlo[tx + 2] < l ? nlo[tx + 2] : l;
                h = nhi[tx] > h ? nhi[tx] : h;
                h = nhi[tx + 2] > h ? nhi[tx + 2] : h;
                uint8_t t = (uint8_t)(h - l) >= fl[tx] && (uint8_t)(h - l) >= contrast_min ? (uint8_t)(l + ((h - l + 2) >> 2)) : 0;
                tt[tx] = t;
                any |= t;
                high_floor |= fl[tx] > rfloor;
            }
        }
        if (high_floor && !ctx->boxed_source) {
            if (!shadow) {
                min3_max3(nlo + 1, nhi + 1, lo_up, lo_mid, lo_dn, hi_up, hi_mid, hi_dn, tw);
                nlo[0] = nlo[1], nhi[0] = nhi[1], nlo[tw + 1] = nlo[tw], nhi[tw + 1] = nhi[tw];
            }
            fl_dirty = rescue_calm_tiles(L, lw, lh, ty, tw, th, shadow, half, contrast_min, rfloor, ctx->rescue_delta,
                                         nlo, nhi, fl, tt, ctx->scratch->calm, ctx->scratch->calm + 4 * (size_t)tw,
                                         calm_valid);
            if (fl_dirty) any = 1;
        }

        int y0 = ty * TILE;
        int y1 = y0 + TILE < lh ? y0 + TILE : lh;
        if (!any) {
            if (fl_dirty) {
                if (ctx->floor_uniform) memset(fl, ctx->floors[0], (size_t)tw);
                else floor_row = -1;
            }
            continue;
        }
        if (half) {
            const int r0 = 2 * ty, has_two = r0 + 1 < hh2;
            const int u = (r0 > 0 ? r0 - 1 : r0) & 7;
            const int m0 = r0 & 7;
            const int m1 = (has_two ? r0 + 1 : r0) & 7;
            const int d = (r0 + 2 < hh2 ? r0 + 2 : has_two ? r0 + 1 : r0) & 7;
#ifdef NAPA_SSSE3_DISPATCH
            if (ctx->ssse3)
                half_rows_threshold_ssse3(hmin + u * hs, hmin + m0 * hs, hmin + m1 * hs, hmin + d * hs,
                                          hmax + u * hs, hmax + m0 * hs, hmax + m1 * hs, hmax + d * hs,
                                          tt, half_floors, hthr, hthr + hs, hw2, has_two, contrast_min, ctx->limit_half_cap);
            else
#endif
            half_rows_threshold(hmin + u * hs, hmin + m0 * hs, hmin + m1 * hs, hmin + d * hs,
                                hmax + u * hs, hmax + m0 * hs, hmax + m1 * hs, hmax + d * hs,
                                tt, half_floors, hthr, hthr + hs, hw2, has_two, contrast_min, ctx->limit_half_cap);
        } else {
            expand4(trow, tt, tw);
            memset(trow + lw, 0, (size_t)(4 * tw + 64 - lw)); /* nothing past the row is dark */
        }
        if (fl_dirty) {
            if (ctx->floor_uniform) memset(fl, ctx->floors[0], (size_t)tw);
            else floor_row = -1;
        }
        if (paired) {
            const int words = (lw + 63) / 64, stride = words + 1;
            for (int y = y0; y < y1; y += 2) {
                const int has_bottom = y + 1 < y1, side = (y >> 1) & 1;
                uint64_t *top = ctx->level_bits + (size_t)y * stride;
                if (half) {
                    const uint8_t *thresholds = hthr + ((y - y0) >> 1) * hs;
                    level_pair_bits_half(ctx, L, lw, lh, y, has_bottom, thresholds, top, stride);
                    if (ctx->boxed_source && ctx->quiet_budget > QUIET_BASE_BUDGET) {
                        filter_boxed_bridges(ctx, lw, lh, y, thresholds, top);
                        if (has_bottom) filter_boxed_bridges(ctx, lw, lh, y + 1, thresholds, top + stride);
                    }
                } else {
                    level_row_bits(ctx, L, lw, lh, y, trow, top);
                    top[words] = 0;
                    if (has_bottom) {
                        level_row_bits(ctx, L, lw, lh, y + 1, trow, top + stride);
                        top[stride + words] = 0;
                    }
                }
                row_link *rank = ctx->scratch->pair_rank + (size_t)side * (lw / 2 + 2);
                const row_link *prank = prev_y == y - 1 ? ctx->scratch->pair_rank + (size_t)(side ^ 1) * (lw / 2 + 2) : NULL;
#ifdef NAPA_SSSE3_DISPATCH
                if (hw) {
#if !defined(_MSC_VER)
                    if (ctx->popcnt & 2)
                        n = label_row_pair_x86_bmi2(ctx, lw, lh, factor, y, has_bottom, n, prank, rank,
                                                    masks[side], prefixes[side], masks[side ^ 1], prefixes[side ^ 1],
                                                    pair_scratch, prefixes[2]);
                    else
#endif
                        n = label_row_pair_x86(ctx, lw, lh, factor, y, has_bottom, n, prank, rank,
                                               masks[side], prefixes[side], masks[side ^ 1], prefixes[side ^ 1],
                                               pair_scratch, prefixes[2]);
                } else
#endif
                n = label_row_pair(ctx, lw, lh, factor, y, has_bottom, n, prank, rank,
                                   masks[side], prefixes[side], pair_scratch, prefixes[2], hw);
                prev_y = y + has_bottom;
            }
            continue;
        }
        uint64_t *bits = ctx->scratch->row_bits;
        for (int y = y0; y < y1; y++) {
            if (half && !((y - y0) & 1)) {
                expand2(trow, hthr + ((y - y0) >> 1) * hs, hw2);
                memset(trow + lw, 0, (size_t)(4 * tw + 64 - lw));
            }
            level_row_bits(ctx, L, lw, lh, y, trow, bits);
            if (half && ctx->boxed_source && ctx->quiet_budget > QUIET_BASE_BUDGET)
                filter_boxed_bridges(ctx, lw, lh, y, hthr + ((y - y0) >> 1) * hs, bits);
            /* Shadow labelling labels each run as it is emitted, against the row above's edge index; split
             * labelling stores the rows' runs unlabelled and joins them below (join_rows). */
            if (!split) index_edges(bits, bits, (lw + 63) / 64, masks[y & 1], prefixes[y & 1], hw);
            int start = n;
            if (!split && prev_y == y - 1 && prev_start < prev_end)
                n = extract_labeled_runs(ctx, bits, lw, lh, factor, y, n, prev_start,
                                        masks[(y & 1) ^ 1], prefixes[(y & 1) ^ 1], shadow, hw);
            else n = extract_runs(bits, lw, y, R, n);
            if (split || prev_y != y - 1 || prev_start == prev_end)
                for (int i = start; i < n; i++) P[i] = i;
            if (prev_y == y - 1 && split) {
                /* Two adjacent rows touch at most once per run of either. */
                size_t most = 2 * ((size_t)(prev_end - prev_start) + (size_t)(n - start));
                if (*contacts->diag_n + most > *contacts->diag_capacity) {
                    size_t cap = *contacts->diag_capacity ? 2 * *contacts->diag_capacity : 4096;
                    while (cap < *contacts->diag_n + most) cap *= 2;
                    int32_t *p = (int32_t *)realloc(*contacts->diag, cap * sizeof(int32_t));
                    if (p == NULL) return -1;
                    *contacts->diag = p;
                    *contacts->diag_capacity = cap;
                }
                if (split == 2 && *contacts->neck_n + most > *contacts->neck_capacity) {
                    size_t cap = *contacts->neck_capacity ? 2 * *contacts->neck_capacity : 4096;
                    while (cap < *contacts->neck_n + most) cap *= 2;
                    int32_t *p = (int32_t *)realloc(*contacts->neck, cap * sizeof(int32_t));
                    if (p == NULL) return -1;
                    *contacts->neck = p;
                    if ((p = (int32_t *)realloc(*contacts->neck_root, cap * sizeof(int32_t))) == NULL) return -1;
                    *contacts->neck_root = p;
                    *contacts->neck_capacity = cap;
                }
                if (split == 2) join_rows(ctx, contacts, R, P, prev_start, prev_end, start, n, 2, lw, lh, factor, shadow);
                else join_rows(ctx, contacts, R, P, prev_start, prev_end, start, n, 1, lw, lh, factor, shadow);
            }
            prev_y = y, prev_start = start, prev_end = n;
        }
    }
    return n;
}
static int threshold_index_generic(const label_context *ctx, const label_contacts *contacts,
                                   int lw, int lh, int factor, int split, int shadow, int ty0, int ty1, int base) {
    /* Keep the common ordinary loop free of recovery-mode branches. */
    if (!split && !shadow) return threshold_index_impl(ctx, contacts, lw, lh, factor, 0, 0, 0, ty0, ty1, base);
    return threshold_index_impl(ctx, contacts, lw, lh, factor, split, shadow, 0, ty0, ty1, base);
}
#ifdef NAPA_SSSE3_DISPATCH
__attribute__((target("popcnt"))) static int threshold_index_popcnt(const label_context *ctx, const label_contacts *contacts,
                                   int lw, int lh, int factor, int split, int shadow, int ty0, int ty1, int base) {
    /* Keep the common ordinary loop free of recovery-mode branches. */
    if (!split && !shadow) return threshold_index_impl(ctx, contacts, lw, lh, factor, 0, 0, 1, ty0, ty1, base);
    return threshold_index_impl(ctx, contacts, lw, lh, factor, split, shadow, 1, ty0, ty1, base);
}
#endif
static int threshold_context(const label_context *ctx, const label_contacts *contacts,
                                   int lw, int lh, int factor, int split, int shadow, int ty0, int ty1, int base) {
#ifdef NAPA_SSSE3_DISPATCH
    if (ctx->popcnt) return threshold_index_popcnt(ctx, contacts, lw, lh, factor, split, shadow, ty0, ty1, base);
#endif
    return threshold_index_generic(ctx, contacts, lw, lh, factor, split, shadow, ty0, ty1, base);
}

static int threshold_rows(napa_detector *det, int lw, int lh, int factor, int split, int shadow, int ty0, int ty1, int base) {
    label_context ctx = label_context_for(det);
    label_contacts contacts = label_contacts_for(det);
    return threshold_context(&ctx, &contacts, lw, lh, factor, split, shadow, ty0, ty1, base);
}

/* ---------------------------------------------------------------- banded labelling */

/* Banded labelling (napa_set_threads). The level's tile rows are cut into contiguous bands; each band is
 * thresholded and labelled on its own, into its own runs, exactly as the serial pass would, except that its
 * first row has no row above. The bands' runs are then concatenated in raster order and each band's first
 * row is joined to the row above it with the same contact rule. Every union links the larger root to the
 * smaller, so a component's root is always its first run: the components, their raster order and every
 * later stage are identical to the serial pass. Only ordinary and shadow labelling are banded; split
 * labelling defers contacts in order and stays serial. Ordinary labelling's row pairs start on each tile
 * row's first row, so a band (whole tile rows) starts on a pair, and join_band_pairs joins it to the pair
 * above; each band writes only its own rows of the shared dark bits (level_bits). */

typedef struct napa_band napa_band;
struct napa_band {
    size_t at; /* the band's runs and parents start here in band_arenas[worker] */
    int worker, ty0, ty1, n, offset; /* offset: where the band's runs go in the level's runs */
};

typedef struct {
    napa_detector *det;
    int lw, lh, factor, shadow;
    const int *first, *need; /* with the deferred rake: band k's rows lie in chunks [first[k], need[k]) */
} band_job;

/* Room in a for at least `runs` runs; doubling, so a thread's arena settles after a few frames. */
static int arena_reserve(band_arena *a, size_t runs) {
    if (runs > a->run_capacity) {
        size_t cap = a->run_capacity ? 2 * a->run_capacity : 4096;
        while (cap < runs) cap *= 2;
        void *p;
        if ((p = realloc(a->runs, cap * sizeof(napa_run))) == NULL) return -1;
        a->runs = (napa_run *)p;
        if ((p = realloc(a->parent, cap * sizeof(int32_t))) == NULL) return -1;
        a->parent = (int32_t *)p;
        a->run_capacity = cap;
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

/* Each band receives its thread's buffers (runs and parents after those of the thread's earlier bands), shared
 * read-only inputs and its own rows of level_bits and optional output extrema. Split contact storage is absent. */
static void band_label(void *arg, int k, int worker) {
    band_job *job = (band_job *)arg;
    napa_band *b = &job->det->bands[k];
    band_arena *a = &job->det->band_arenas[worker];
    label_context ctx = label_context_for(job->det);
    if (k != 0) {
        /* Only band zero knows its final offset before labelling. */
        if (arena_reserve(a, a->used + (size_t)(b->ty1 - b->ty0) * TILE * ((size_t)job->lw / 2 + 1) + 1) != 0) {
            b->n = -1;
            return;
        }
        b->worker = worker, b->at = a->used;
        ctx.runs = a->runs + b->at, ctx.parent = a->parent + b->at;
    }
    ctx.scratch = &a->scratch;
    const int base = b->ty0 > 0 ? b->ty0 - 1 : 0;
    b->n = threshold_context(&ctx, NULL, job->lw, job->lh, job->factor, 0, job->shadow, b->ty0, b->ty1, base);
    if (k != 0 && b->n > 0) a->used += (size_t)b->n;
}

/* Band k's runs into the level's arrays at its offset, parents shifted with them. */
static void band_place(void *arg, int k, int worker) {
    (void)worker;
    k++; /* band zero is already in place */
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
enum { RAKE_CHUNK = 32 }; /* rows the raker marks done at a time */

/* Rows [y0, y1) of the level that contrast_floors_raked left (all but every 8th), raked and inverted as it would
 * have. */
static void rake_rows(napa_detector *det, int lw, int y0, int y1) {
    for (int y = y0; y < y1; y++) {
        if (!(y & 7)) continue;
        uint8_t *row = det->level + (size_t)y * lw;
#if defined(NAPA_LINUX_AARCH64) && defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
        if (det->rake_s == 2 && lw <= det->rake_width / 2) {
            const int nxt = ((y + 2) & 7) ? y + 2 : y + 3;
            const uint8_t *src = det->rake_img + (size_t)y * 2 * det->rake_stride;
            if (nxt < y1) gather2_pf(row, src, det->rake_img + (size_t)nxt * 2 * det->rake_stride, lw);
            else gather2(row, src, lw);
            if (det->rake_invert) invert_bytes(row, (size_t)lw);
            continue;
        }
#endif
#if defined(NAPA_LINUX_AARCH64) && (defined(__GNUC__) || defined(__clang__)) && !defined(NAPA_NO_SIMD)
        const int next = y + 2;
        if (next < y1 && (next & 7)) {
            const uint8_t *ahead = det->rake_img + (size_t)next * det->rake_s * det->rake_stride;
            int n = (lw - 1) * det->rake_s + 1;
            if (n > 6 * 64) n = 6 * 64;
            for (int x = 0; x < n; x += 64) __builtin_prefetch(ahead + x, 0, 0);
        }
#endif
        gather_image_row(row, det->rake_img + (size_t)y * det->rake_s * det->rake_stride, lw, det->rake_s, det->rake_width, det->ssse3);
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

/* The deferred rows, before a threshold that isn't banded. */
static void finish_rake(napa_detector *det, int lw, int lh) {
    if (!det->rake_deferred) return;
    rake_rest_job j = {det, lw, lh, det->rake_next};
    pool_run(det->pool, rake_rest, &j, (lh + RAKE_CHUNK - 1) / RAKE_CHUNK - det->rake_next);
    det->rake_deferred = 0;
}

/* Index 0 rakes the deferred rows chunk by chunk, in order, from where the floors' run left off; index k + 1 labels
 * band k once its chunks are raked. */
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
    pool_await(det->pool, det->rake_done, job->first[i - 1], job->need[i - 1]);
    band_label(arg, i - 1, worker);
}

static int threshold_banded(napa_detector *det, int lw, int lh, int factor, int shadow) {
    const int tw = (lw + TILE - 1) / TILE, th = (lh + TILE - 1) / TILE;
    /* A few bands per thread even out uneven rows; each keeps at least four tile rows. */
    int bands = det->threads * 3;
    if (bands > th / 4) bands = th / 4;
    if (bands < 2) {
        finish_rake(det, lw, lh);
        return threshold_rows(det, lw, lh, factor, 0, shadow, 0, th, 0);
    }
    if (bands > det->band_count) {
        napa_band *p = (napa_band *)realloc(det->bands, (size_t)bands * sizeof(napa_band));
        if (p == NULL) return -1;
        memset(p + det->band_count, 0, (size_t)(bands - det->band_count) * sizeof(napa_band));
        det->bands = p, det->band_count = bands;
    }
    /* Guided heights: band k gets (1.8 - 1.6 k / (bands - 1)) even shares, in whole tile rows, and at least four. */
    int edge[NAPA_MAX_THREADS * 3 + 1];
    edge[0] = 0, edge[bands] = th;
    for (int k = 1; k < bands; k++) {
        /* shares before band k: 1.8 k - 0.8 k (k - 1) / (bands - 1), of bands in all */
        const double before = 1.8 * k - 0.8 * k * (k - 1) / (bands - 1);
        edge[k] = (int)(th * before / bands + 0.5);
        if (edge[k] < edge[k - 1] + 4) edge[k] = edge[k - 1] + 4;
    }
    for (int k = bands - 1; k > 0; k--)
        if (edge[k] > edge[k + 1] - 4) edge[k] = edge[k + 1] - 4;
    for (int k = 0; k < bands; k++) {
        napa_band *b = &det->bands[k];
        b->ty0 = edge[k], b->ty1 = edge[k + 1];
    }
    for (int w = 0; w < det->threads; w++) { /* one tile-row ring per worker */
        det->band_arenas[w].used = 0;
        if (scratch_reserve(&det->band_arenas[w].scratch, (size_t)lw, (size_t)4 * tw) != 0) return -1;
    }
    band_job job = {det, lw, lh, factor, shadow, NULL, NULL};
    if (det->rake_deferred) {
        const int chunks = (lh + RAKE_CHUNK - 1) / RAKE_CHUNK;
        int first[NAPA_MAX_THREADS * 3], need[NAPA_MAX_THREADS * 3];
        for (int k = 0; k < bands; k++) {
            /* The rows a band reads: its tile rows and one either side (tile extrema), a tile row more, and for
             * narrow levels (lw < 64) any following rows touched by dark_bits' rounded 64-byte load at the last row. */
            const int r0 = (det->bands[k].ty0 - 1) * TILE, r1_ext = (det->bands[k].ty1 + 2) * TILE;
            const int dark_end = det->bands[k].ty1 * TILE - 1 +
                (int)(((((size_t)lw + 63) & ~(size_t)63) + (size_t)lw - 1) / (size_t)lw);
            const int r1 = dark_end > r1_ext ? dark_end : r1_ext;
            first[k] = r0 > 0 ? r0 / RAKE_CHUNK : 0;
            need[k] = r1 < lh ? (r1 + RAKE_CHUNK - 1) / RAKE_CHUNK : chunks;
        }
        job.first = first, job.need = need;
        pool_run(det->pool, rake_band_job, &job, bands + 1);
        det->rake_deferred = 0;
    } else pool_run(det->pool, band_label, &job, bands);

    int n = 0;
    det->diag_n = det->neck_n = 0;
    for (int k = 0; k < bands; k++) {
        if (det->bands[k].n < 0) return -1;
        det->bands[k].offset = n;
        n += det->bands[k].n;
    }
    /* Copying small batches costs less than handing them back to the workers. */
    pool_run(n >= 16384 ? det->pool : NULL, band_place, &job, bands - 1);
    n = 0;
    label_context ctx = label_context_for(det);
    for (int k = 0; k < bands; k++) {
        const napa_band *b = &det->bands[k];
        const int y = b->ty0 * TILE;
        if (k > 0 && !shadow) join_band_pairs(&ctx, lw, lh, factor, y, n, n + b->n);
        else if (k > 0) join_band_rows(&ctx, y, n, n + b->n);
        n += b->n;
    }
    return n;
}

static int threshold_level(napa_detector *det, int lw, int lh, int factor, int split, int shadow) {
    if (!split && pool_for(det, (size_t)lw * lh)) return threshold_banded(det, lw, lh, factor, shadow);
    finish_rake(det, lw, lh);
    return threshold_rows(det, lw, lh, factor, split, shadow, 0, (lh + TILE - 1) / TILE, 0);
}


enum { INITIAL_PROFILE_POINTS = 11, REFINEMENT_PROFILE_POINTS = 15 };

/* Bilinear profiles at 16.16 positions, returned at 40.24 precision. The caller checks image bounds and pads
 * prof to a multiple of four: the SIMD path writes all four lanes of the final group, even past K. */
#if defined(NAPA_SSE2) || (defined(NAPA_LINUX_AARCH64) && defined(__GNUC__) && !defined(__clang__)) || \
    (defined(NAPA_NO_SIMD) && (defined(__x86_64__) || defined(_M_X64)))
#define NAPA_PROFILE_INLINE NAPA_FORCE_INLINE
#else
#define NAPA_PROFILE_INLINE
#endif

static NAPA_PROFILE_INLINE void profile_fixed(const uint8_t *img, int stride, int32_t fxp, int32_t fyp, int32_t ixp, int32_t iyp, int K,
                          uint32_t *prof) {
#ifdef NAPA_SSE2
    /* Vectors are built in registers, not stored point by point and loaded back four at a time: a load
     * spanning several smaller pending stores can't be forwarded from them and waits for them to retire.
     * Positions are the running sums as lane offsets; four points' pixel pairs pack into one 64-bit word. */
    const __m128i zero = _mm_setzero_si128(), one = _mm_set1_epi32(4096), low15 = _mm_set1_epi32(0x7fff);
    __m128i px = _mm_add_epi32(_mm_set1_epi32(fxp), _mm_setr_epi32(0, ixp, 2 * ixp, 3 * ixp));
    __m128i py = _mm_add_epi32(_mm_set1_epi32(fyp), _mm_setr_epi32(0, iyp, 2 * iyp, 3 * iyp));
    const __m128i px4 = _mm_set1_epi32(4 * ixp), py4 = _mm_set1_epi32(4 * iyp);
    for (int g = 0; g < K; g += 4, px = _mm_add_epi32(px, px4), py = _mm_add_epi32(py, py4)) {
        uint64_t u = 0, d = 0; /* lanes past K stay zero; their results are never read */
        for (int k = 0; k < 4 && g + k < K; k++, fxp += ixp, fyp += iyp) {
            const uint8_t *q = img + (size_t)(fyp >> 16) * stride + (fxp >> 16);
            uint16_t a, b;
            memcpy(&a, q, 2), memcpy(&b, q + stride, 2); /* x86 is little-endian: low byte left */
            u |= (uint64_t)a << (16 * k), d |= (uint64_t)b << (16 * k);
        }
        /* Weights as 16-bit pairs (4096 - f, f): f is bits 4-15 of the position. */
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
        __m128i lo = _mm_or_si128(_mm_and_si128(top, low15), _mm_slli_epi32(_mm_and_si128(bot, low15), 16));
        __m128i hi = _mm_or_si128(_mm_srli_epi32(top, 15), _mm_slli_epi32(_mm_srli_epi32(bot, 15), 16));
        __m128i v = _mm_add_epi32(_mm_slli_epi32(_mm_madd_epi16(hi, wy), 15), _mm_madd_epi16(lo, wy));
        _mm_storeu_si128((__m128i *)(prof + g), v);
    }
#elif defined(__aarch64__) && defined(__AARCH64EL__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
    /* The scalar formula four samples at a time, all in exact integer arithmetic. Byte pairs move
     * to the NEON registers as two packed words (little-endian: low byte left) instead of through
     * memory, and positions are running sums, as in the SSE2 path above. */
    static const int32_t lanes[4] = {0, 1, 2, 3};
    const int32x4_t frac = vdupq_n_s32(4095);
    int32x4_t px = vaddq_s32(vdupq_n_s32(fxp), vmulq_s32(vdupq_n_s32(ixp), vld1q_s32(lanes)));
    int32x4_t py = vaddq_s32(vdupq_n_s32(fyp), vmulq_s32(vdupq_n_s32(iyp), vld1q_s32(lanes)));
    const int32x4_t px4 = vdupq_n_s32(4 * ixp), py4 = vdupq_n_s32(4 * iyp);
    for (int j = 0; j < K; j += 4, px = vaddq_s32(px, px4), py = vaddq_s32(py, py4)) {
        uint64_t u = 0, d = 0; /* lanes past K stay zero; their results are never read */
        for (int k = 0; k < 4 && j + k < K; k++, fxp += ixp, fyp += iyp) {
            const uint8_t *q = img + (size_t)(fyp >> 16) * stride + (fxp >> 16);
            uint16_t a, b;
            memcpy(&a, q, 2), memcpy(&b, q + stride, 2);
            u |= (uint64_t)a << (16 * k), d |= (uint64_t)b << (16 * k);
        }
        const uint8x8_t uv = vreinterpret_u8_u64(vcreate_u64(u));
        const uint8x8_t dv = vreinterpret_u8_u64(vcreate_u64(d));
        /* Unzip interleaved byte pairs across both rows: low half is top row, high half is bottom row. */
        const uint8x8_t lo = vuzp1_u8(uv, dv), hi = vuzp2_u8(uv, dv);
        const int16x8_t base = vreinterpretq_s16_u16(vmovl_u8(lo));
        const int16x8_t dx = vreinterpretq_s16_u16(vsubl_u8(hi, lo));
        const int16x4_t fx = vmovn_s32(vandq_s32(vshrq_n_s32(px, 4), frac));
        const int32x4_t fy = vandq_s32(vshrq_n_s32(py, 4), frac);
        const int32x4_t top = vmlal_s16(vshll_n_s16(vget_low_s16(base), 12), vget_low_s16(dx), fx);
        const int32x4_t bot = vmlal_s16(vshll_n_s16(vget_high_s16(base), 12), vget_high_s16(dx), fx);
        const int32x4_t diff = vsubq_s32(bot, top);
        /* top*4096 + diff*fy lies in [0, 255<<24]. Its low word is the exact result. */
        vst1q_u32(prof + j, vreinterpretq_u32_s32(vmlaq_s32(vshlq_n_s32(top, 12), diff, fy)));
    }
#elif defined(NAPA_NO_SIMD) && (defined(__x86_64__) || defined(_M_X64))
    if (K <= 16) {
        int32_t t0[16], td[16], b0[16], bd[16], fxs[16], fys[16];
        for (int j = 0; j < K; j++, fxp += ixp, fyp += iyp) {
            const uint8_t *q = img + (size_t)(fyp >> 16) * stride + (fxp >> 16);
            uint16_t a, b;
            memcpy(&a, q, 2), memcpy(&b, q + stride, 2);
            const int32_t a0 = a & 255, b0v = b & 255;
            t0[j] = a0, td[j] = (a >> 8) - a0;
            b0[j] = b0v, bd[j] = (b >> 8) - b0v;
            fxs[j] = (fxp >> 4) & 4095;
            fys[j] = (fyp >> 4) & 4095;
        }
        for (int j = 0; j < K; j++) {
            const int32_t top = (t0[j] << 12) + td[j] * fxs[j];
            const int32_t bot = (b0[j] << 12) + bd[j] * fxs[j];
            prof[j] = ((uint32_t)top << 12) + (uint32_t)(bot - top) * (uint32_t)fys[j];
        }
        return;
    }
    for (int j = 0; j < K; j++, fxp += ixp, fyp += iyp) {
        int x0 = fxp >> 16, y0 = fyp >> 16;
        int32_t fx = (fxp >> 4) & 4095, fy = (fyp >> 4) & 4095;
        const uint8_t *q = img + (size_t)y0 * stride + x0;
        int32_t top = (q[0] << 12) + (q[1] - q[0]) * fx;
        int32_t bot = (q[stride] << 12) + ((q + stride)[1] - q[stride]) * fx;
        prof[j] = ((uint32_t)top << 12) + (uint32_t)(bot - top) * (uint32_t)fy;
    }
#else
    for (int j = 0; j < K; j++, fxp += ixp, fyp += iyp) {
        int x0 = fxp >> 16, y0 = fyp >> 16;
        int32_t fx = (fxp >> 4) & 4095, fy = (fyp >> 4) & 4095;
        const uint8_t *q = img + (size_t)y0 * stride + x0;
        int32_t top = (q[0] << 12) + (q[1] - q[0]) * fx;
        int32_t bot = (q[stride] << 12) + ((q + stride)[1] - q[stride]) * fx;
        prof[j] = ((uint32_t)top << 12) + (uint32_t)(bot - top) * (uint32_t)fy;
    }
#endif
}

#if defined(NAPA_SSE2) || (defined(NAPA_LINUX_AARCH64) && defined(__GNUC__) && !defined(__clang__)) || \
    (defined(NAPA_NO_SIMD) && (defined(__x86_64__) || defined(_M_X64)))
/* Keep both lengths specialized without spilling the surrounding fit state. */
#if defined(NAPA_SSSE3_DISPATCH) && !defined(_MSC_VER) && defined(__x86_64__)
__attribute__((target("sse4.1")))
static NAPA_FORCE_INLINE void profile_fixed_sse41_impl(const uint8_t *img, int stride, int32_t fxp, int32_t fyp,
                                                       int32_t ixp, int32_t iyp, int K, uint32_t *prof) {
    const __m128i zero = _mm_setzero_si128(), one = _mm_set1_epi32(4096);
    const uint8_t *ptrs[16];
    int32_t cx = fxp, cy = fyp;
    for (int j = 0; j < K; j++, cx += ixp, cy += iyp)
        ptrs[j] = img + (size_t)(cy >> 16) * stride + (cx >> 16);
    __m128i px = _mm_add_epi32(_mm_set1_epi32(fxp), _mm_setr_epi32(0, ixp, 2 * ixp, 3 * ixp));
    __m128i py = _mm_add_epi32(_mm_set1_epi32(fyp), _mm_setr_epi32(0, iyp, 2 * iyp, 3 * iyp));
    const __m128i px4 = _mm_set1_epi32(4 * ixp), py4 = _mm_set1_epi32(4 * iyp);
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
        /* Modulo-2^32 sum equals top*(4096-fy) + bot*fy, which lies in [0, 255*2^24] < 2^32. */
        __m128i v = _mm_add_epi32(_mm_slli_epi32(top, 12), _mm_mullo_epi32(_mm_sub_epi32(bot, top), fy));
        _mm_storeu_si128((__m128i *)(prof + g), v);
    }
}
__attribute__((target("sse4.1")))
static NAPA_NOINLINE void profile_fixed_sse41(const uint8_t *img, int stride, int32_t x, int32_t y,
                                              int32_t dx, int32_t dy, int count, uint32_t *prof) {
    if (count == INITIAL_PROFILE_POINTS)
        profile_fixed_sse41_impl(img, stride, x, y, dx, dy, INITIAL_PROFILE_POINTS, prof);
    else if (count == REFINEMENT_PROFILE_POINTS)
        profile_fixed_sse41_impl(img, stride, x, y, dx, dy, REFINEMENT_PROFILE_POINTS, prof);
    else profile_fixed(img, stride, x, y, dx, dy, count, prof);
}
#endif
static NAPA_NOINLINE void profile_fixed_at_edge(const uint8_t *img, int stride, int32_t x, int32_t y,
                                                int32_t dx, int32_t dy, int count, uint32_t *prof) {
    if (count == INITIAL_PROFILE_POINTS)
        profile_fixed(img, stride, x, y, dx, dy, INITIAL_PROFILE_POINTS, prof);
    else if (count == REFINEMENT_PROFILE_POINTS)
        profile_fixed(img, stride, x, y, dx, dy, REFINEMENT_PROFILE_POINTS, prof);
    else profile_fixed(img, stride, x, y, dx, dy, count, prof);
}
#else
#define profile_fixed_at_edge profile_fixed
#endif

#undef NAPA_PROFILE_INLINE

/* ---------------------------------------------------------------- geometry */

/* No edge along side a-b: if it lies on the frame edge, the black border runs to the edge of
 * the image (the camera cut off the white margin, or part of the border), so the dark region ends at the image
 * boundary. Take that boundary as the side for now (its line in *lx, *ly, *dx, *dy); napa_detect measures where
 * the cut-off corners really are (extend_cut_sides). A tilted side can show part of its edge to a later,
 * narrower pass, so fit_sides keeps the mark for the whole fit. Returns 0 if the side isn't on the frame edge.
 * Rare, so kept out of fit_sides' loop. */
static NAPA_NOINLINE int frame_side(const image_view *im, vec2 a, vec2 b, double r_out, double *lx, double *ly,
                                    double *dx, double *dy) {
    double tol = r_out + 1.0, right = im->w - 0.5, bottom = im->h - 0.5;
    if (fabs(b.x - a.x) < fabs(b.y - a.y)) { /* a vertical side: the left or right edge */
        if (fabs(a.x + 0.5) <= tol && fabs(b.x + 0.5) <= tol) *lx = -0.5;
        else if (fabs(a.x - right) <= tol && fabs(b.x - right) <= tol) *lx = right;
        else return 0;
        *ly = a.y, *dx = 0, *dy = 1;
    } else {
        if (fabs(a.y + 0.5) <= tol && fabs(b.y + 0.5) <= tol) *ly = -0.5;
        else if (fabs(a.y - bottom) <= tol && fabs(b.y - bottom) <= tol) *ly = bottom;
        else return 0;
        *lx = a.x, *dx = 1, *dy = 0;
    }
    return 1;
}

/* The native pixels that a compact rim selects on the sensor: the pixel of
 * each expected transition, the samples along both pairs of sides, the box
 * around the print and the order in which the quad reads its cells. Quads
 * that select the same pixels measure the same rim and the same cells. */
typedef struct {
    const uint8_t *pixels;
    int width, height, stride, order, contrast, sharpening;
    int centre[4], first[2], last[2], box[4];
} compact_frame;

/* One measurement of that rim: its four transitions, the ink and paper
 * levels, and the payload cells relative to the decision threshold before
 * and after the shared-mixture refinement, in the quad's reading order. */
typedef struct {
    compact_frame frame;
    double edge[4], upper_midpoint;
    float measured[36], refined[36];
    int ink, paper;
    uint8_t rim, cells, mixture;
} compact_cells;

/* Edge levels for the midpoint-crossing estimator; black >= white disables it. */
typedef struct {
    double black, white;
    double midpoint[3], independent_midpoint[3], cx, cy, scale;
    int has_model, model_pending;
    int compact_grid; /* preliminary compact read: shared pixel mixture or integer raster */
    int final_raster; /* the integer raster passed final validation on the native lattice */
    int supported_word; /* the early read independently supports the measured code */
    uint64_t sampled_word; /* preliminary payload before sharpening */
    uint64_t stable_cells; /* preliminary cell signs preserved by sharpening */
    uint64_t uncertain_cells; /* provisional compact measurements with unstable sign or low margin */
    uint64_t provisional_errors; /* corrections needed by the provisional measured word */
    unsigned all_border_dark : 1, weak_small_border : 1;
    const family_layout *model_family;
    compact_cells compact; /* the preliminary rim measurement, reused when the final quad selects the same pixels */
} edge_levels;

/* A whole set aside for the terminal replay, with the stride and fit policy of the level that found it. */
struct fine_whole {
    component shape;
    int stride, terminal;
};

/* Keep the rare illumination fit's sample arrays off the hot refinement stack. */
static NAPA_NOINLINE void refresh_edge_light(const image_view *im, const vec2 q[4], edge_levels *levels, int visible_only);

enum { INITIAL_SIDE_POINTS = 6 };

static NAPA_FORCE_INLINE int fit_side_line(double px[], double py[], double wt[], int good, double reach,
                     double *lx, double *ly, double *dx, double *dy) {
    /* Weighted total-least-squares line, then one pass dropping outliers. */
    for (int pass = 0; pass < 2; pass++) {
        double sw = 0, mx = 0, my = 0;
        for (int i = 0; i < good; i++) {
            sw += wt[i];
            mx += wt[i] * px[i];
            my += wt[i] * py[i];
        }
        if (sw <= 0) return 0;
#ifdef NAPA_SSE2
        {
            __m128d mm = _mm_div_pd(_mm_set_pd(my, mx), _mm_set1_pd(sw));
            mx = _mm_cvtsd_f64(mm);
            my = _mm_cvtsd_f64(_mm_unpackhi_pd(mm, mm));
        }
#else
        mx /= sw;
        my /= sw;
#endif
        double sxx = 0, syy = 0, sxy = 0;
        for (int i = 0; i < good; i++) {
            double qx = px[i] - mx, qy = py[i] - my;
            sxx += wt[i] * qx * qx;
            syy += wt[i] * qy * qy;
            sxy += wt[i] * qx * qy;
        }
        /* Principal axis (cos t, sin t) with tan 2t = 2 sxy / (sxx - syy), from the half-angle
         * identities instead of atan2, cos and sin: cos t sin t = sxy / r. */
        double spread = sxx - syy, r = sqrt(spread * spread + 4 * sxy * sxy);
        double ct = 1, st = 0;
        if (r > 0) {
            if (spread >= 0) {
                ct = sqrt(0.5 * (1 + spread / r));
                st = sxy / (r * ct);
            } else {
                st = copysign(sqrt(0.5 * (1 - spread / r)), sxy);
                ct = sxy / (r * st);
            }
        }
        (*lx) = mx;
        (*ly) = my;
        (*dx) = ct;
        (*dy) = st;
        if (pass == 0) {
#if defined(NAPA_SSE2) || (defined(NAPA_NO_SIMD) && (defined(__x86_64__) || defined(_M_X64)))
            const double lim = 1.0 + 0.1 * reach, ndy = -(*dy), ddx = *dx;
            if (good <= NAPA_SIDE_SAMPLES) {
                uint8_t keep[NAPA_SIDE_SAMPLES];
                int kept = 0;
                for (int i = 0; i < good; i++) {
                    uint8_t ok = (uint8_t)(fabs((px[i] - mx) * ndy + (py[i] - my) * ddx) <= lim);
                    keep[i] = ok;
                    kept += ok;
                }
                /* Keep the original fit and samples unless enough inliers support a refit. */
                if (kept == good || kept < 3 || 2 * kept < good) break;
                kept = 0;
                for (int i = 0; i < good; i++) {
                    if (keep[i]) {
                        px[kept] = px[i];
                        py[kept] = py[i];
                        wt[kept] = wt[i];
                        kept++;
                    }
                }
                good = kept;
            } else {
                int kept = 0;
                for (int i = 0; i < good; i++)
                    if (fabs((px[i] - mx) * ndy + (py[i] - my) * ddx) <= lim) kept++;
                if (kept == good || kept < 3 || 2 * kept < good) break;
                kept = 0;
                for (int i = 0; i < good; i++) {
                    if (fabs((px[i] - mx) * ndy + (py[i] - my) * ddx) <= lim) {
                        px[kept] = px[i];
                        py[kept] = py[i];
                        wt[kept] = wt[i];
                        kept++;
                    }
                }
                good = kept;
            }
#else
            int kept = 0;
            for (int i = 0; i < good; i++) {
                double dist = fabs((px[i] - mx) * (-(*dy)) + (py[i] - my) * (*dx));
                if (dist <= 1.0 + 0.1 * reach) kept++;
            }
            /* Keep the original fit and samples unless enough inliers support a refit. */
            if (kept == good || kept < 3 || 2 * kept < good) break;
            kept = 0;
            for (int i = 0; i < good; i++) {
                double dist = fabs((px[i] - mx) * (-(*dy)) + (py[i] - my) * (*dx));
                if (dist <= 1.0 + 0.1 * reach) {
                    px[kept] = px[i];
                    py[kept] = py[i];
                    wt[kept] = wt[i];
                    kept++;
                }
            }
            good = kept;
#endif
        }
    }
    return 1;
}

/* When the window ends between the first and second cells, the falling edge
 * beyond a white payload cell is only partially observed. Profiles on that
 * edge and on the confirmed rim can put the TLS line between them with neither
 * edge represented: on a compact side (six profiles) with equal support, or
 * with the rim in the majority when the payload profiles tilt the line enough
 * for its outlier pass to reject a rim profile and keep a payload one. */
static NAPA_NOINLINE int fit_unresolved_side(double px[], double py[], double wt[], int good, double reach,
                                             vec2 a, vec2 b, double nx, double ny, double cell,
                                             double *lx, double *ly, double *dx, double *dy) {
    double x[NAPA_SIDE_SAMPLES], y[NAPA_SIDE_SAMPLES], w[NAPA_SIDE_SAMPLES];
    double ix[NAPA_SIDE_SAMPLES], iy[NAPA_SIDE_SAMPLES];
    int kept = 0, inward = 0;
    for (int i = 0; i < good; i++) {
        const double offset = (px[i] - a.x) * nx + (py[i] - a.y) * ny;
        if (fabs(offset) <= 0.5) {
            x[kept] = px[i], y[kept] = py[i], w[kept++] = wt[i];
        } else if (offset < cell) {
            kept = 0;
            break;
        } else {
            ix[inward] = px[i], iy[inward++] = py[i];
        }
    }
    if (!fit_side_line(px, py, wt, good, reach, lx, ly, dx, dy)) return 0;
    const double alignment = *dx * ny - *dy * nx;
    const double da = ((*lx - a.x) * -(*dy) + (*ly - a.y) * *dx) * alignment;
    const double db = ((*lx - b.x) * -(*dy) + (*ly - b.y) * *dx) * alignment;
    if (good == INITIAL_SIDE_POINTS && 2 * kept == good) {
        /* Only move a line that misses the seed inward along its entire
         * length. A line crossing the seed can describe a genuine tilt. */
        if (da > 0.5 && db > 0.5) return fit_side_line(x, y, w, kept, reach, lx, ly, dx, dy);
    } else if (2 * kept > good && kept < good && (fabs(da) > 0.5 || fabs(db) > 0.5)) {
        /* A line that leaves the seed is a real correction unless it treats a
         * rim profile as an outlier while still passing through a payload one
         * (fit_side_line's outlier distance). */
        const double limit = 1.0 + 0.1 * reach;
        int rim_out = 0, payload_in = 0;
        for (int i = 0; i < kept; i++) rim_out |= fabs((x[i] - *lx) * -(*dy) + (y[i] - *ly) * *dx) > limit;
        for (int i = 0; i < inward; i++) payload_in |= fabs((ix[i] - *lx) * -(*dy) + (iy[i] - *ly) * *dx) <= limit;
        if (rim_out && payload_in) return fit_side_line(x, y, w, kept, reach, lx, ly, dx, dy);
    }
    return 1;
}

/* Wide profiles can cross a nearby cell. Require a majority within half a
 * native pixel of a line through two samples before discarding a crossing. */
static int fit_profile_majority(const double px[], const double py[], const double wt[], int n, double reach,
                                double *lx, double *ly, double *dx, double *dy) {
    int mask = 0, count = n / 2;
    double score = 0;
    for (int a = 0; a < n - 2; a++) for (int b = a + 2; b < n; b++) {
        double ux = px[b] - px[a], uy = py[b] - py[a];
        double d2 = ux * ux + uy * uy;
        if (d2 < 4) continue;
        int inside = 0, support = 0;
        double weight = 0;
        for (int k = 0; k < n; k++) {
            double off = (px[k] - px[a]) * uy - (py[k] - py[a]) * ux;
            if (off * off > 0.25 * d2) continue;
            inside |= 1 << k;
            support++;
            weight += wt[k];
        }
        if (support > count || (support == count && weight > score)) {
            mask = inside;
            count = support;
            score = weight;
        }
    }
    if (count < 3 || 2 * count <= n || count == n) return 0;
    double x[INITIAL_SIDE_POINTS], y[INITIAL_SIDE_POINTS], weights[INITIAL_SIDE_POINTS];
    int kept = 0;
    for (int k = 0; k < n; k++) if ((mask >> k) & 1) {
        x[kept] = px[k];
        y[kept] = py[k];
        weights[kept] = wt[k] * wt[k];
        kept++;
    }
    return fit_side_line(x, y, weights, kept, reach, lx, ly, dx, dy);
}

/* Final edge samples can follow a lens-curved border rather than a straight line.
 * Fit normal displacement in pixels against tangent position / side length - 0.5.
 * Keep TLS unless the same raw samples strongly support a quadratic model. */
typedef struct {
    vec2 a;
    double ex, ey, nx, ny, len, c[3];
    int qualified;
} curve_side;

static void fit_curve_side(curve_side *s, vec2 a, vec2 b, const double *px, const double *py,
                           const double *wt, int n) {
    memset(s, 0, sizeof *s);
    s->a = a;
    s->len = vec_length(b.x - a.x, b.y - a.y);
    /* n is at most fit_sides_impl's NAPA_SIDE_SAMPLES samples per side. */
    if (n < 12 || n > NAPA_SIDE_SAMPLES || !(s->len >= 6)) return;
    s->ex = (b.x - a.x) / s->len;
    s->ey = (b.y - a.y) / s->len;
    s->nx = -s->ey;
    s->ny = s->ex;
    double m[5] = {0}, v[3] = {0}, half[2] = {0};
    double us[NAPA_SIDE_SAMPLES], ys[NAPA_SIDE_SAMPLES]; /* each sample's tangent and normal position, for the residuals */
    for (int i = 0; i < n; i++) {
        double u = ((px[i] - a.x) * s->ex + (py[i] - a.y) * s->ey) / s->len - 0.5;
        double y = (px[i] - a.x) * s->nx + (py[i] - a.y) * s->ny;
        if (!isfinite(u) || !isfinite(y) || !(wt[i] > 0) || !isfinite(wt[i])) return;
        us[i] = u, ys[i] = y;
        half[u >= 0] += wt[i];
        const double w = wt[i], wy = w * y, u2 = u * u, u3 = u2 * u, u4 = u3 * u;
        m[0] += w, m[1] += w * u, m[2] += w * u2, m[3] += w * u3, m[4] += w * u4;
        v[0] += wy, v[1] += wy * u, v[2] += wy * u2;
    }
    /* Require meaningful weighted support across the side and a conditioned tangent spread. */
    if (!(m[0] > 0) || half[0] < 0.15 * m[0] || half[1] < 0.15 * m[0]) return;
    double variance = m[2] / m[0] - (m[1] / m[0]) * (m[1] / m[0]);
    if (!(variance >= 0.02)) return;
    double det = m[0] * m[2] - m[1] * m[1];
    double line[2] = {(v[0] * m[2] - v[1] * m[1]) / det,
                      (v[1] * m[0] - v[0] * m[1]) / det};
    /* Reject the common nearly straight side before solving the larger system. */
    double sse1 = 0;
    for (int i = 0; i < n; i++) {
        const double u = us[i], y = ys[i];
        const double r1 = y - line[0] - line[1] * u;
        sse1 += wt[i] * r1 * r1;
    }
    if (!isfinite(sse1) || sse1 < 0.01 * m[0]) return;

    double A[3][4];
    for (int j = 0; j < 3; j++) {
        for (int k = 0; k < 3; k++) A[j][k] = m[j + k] / m[0];
        A[j][3] = v[j] / m[0];
    }
    for (int j = 0; j < 3; j++) {
        int pivot = j;
        for (int k = j + 1; k < 3; k++)
            if (fabs(A[k][j]) > fabs(A[pivot][j])) pivot = k;
        if (!(fabs(A[pivot][j]) > 1e-7)) return;
        for (int k = j; k < 4; k++) {
            double tmp = A[pivot][k];
            A[pivot][k] = A[j][k];
            A[j][k] = tmp;
        }
        double p = A[j][j];
        for (int k = j; k < 4; k++) A[j][k] /= p;
        for (int k = 0; k < 3; k++) {
            if (k == j) continue;
            double f = A[k][j];
            for (int z = j; z < 4; z++) A[k][z] -= f * A[j][z];
        }
    }
    for (int j = 0; j < 3; j++) {
        s->c[j] = A[j][3];
        if (!isfinite(s->c[j])) return;
    }
    double sse2 = 0;
    for (int i = 0; i < n; i++) {
        const double u = us[i], y = ys[i];
        const double r2 = y - s->c[0] - u * (s->c[1] + u * s->c[2]);
        sse2 += wt[i] * r2 * r2;
    }
    /* Require 75% less residual energy. */
    s->qualified = isfinite(sse2) && sse2 <= 0.25 * sse1;
}

static void curve_value(const curve_side *s, double lx, double ly, double dx, double dy,
                        vec2 p, double *value, double *gx, double *gy) {
    if (!s->qualified) {
        *value = (p.x - lx) * (-dy) + (p.y - ly) * dx;
        *gx = -dy;
        *gy = dx;
        return;
    }
    double u = ((p.x - s->a.x) * s->ex + (p.y - s->a.y) * s->ey) / s->len - 0.5;
    *value = (p.x - s->a.x) * s->nx + (p.y - s->a.y) * s->ny - s->c[0] - u * (s->c[1] + u * s->c[2]);
    double slope = (s->c[1] + 2 * u * s->c[2]) / s->len;
    *gx = s->nx - slope * s->ex;
    *gy = s->ny - slope * s->ey;
}

static int intersect_curves(const curve_side sides[4], const vec2 in[4], const vec2 tls[4],
                            const double lx[4], const double ly[4], const double dx[4], const double dy[4],
                            double reach, vec2 result[4]) {
    int qualified = 0;
    for (int k = 0; k < 4; k++) qualified += sides[k].qualified;
    if (!qualified) return 0;
    for (int k = 0; k < 4; k++) {
        int p = (k + 3) & 3, settled = 0;
        vec2 x = tls[k];
        for (int iter = 0; iter < 8; iter++) {
            double f[2], gx[2], gy[2];
            int z[2] = {p, k};
            for (int j = 0; j < 2; j++)
                curve_value(&sides[z[j]], lx[z[j]], ly[z[j]], dx[z[j]], dy[z[j]], x, &f[j], &gx[j], &gy[j]);
            if (!isfinite(f[0]) || !isfinite(f[1]) || !isfinite(gx[0]) || !isfinite(gx[1]) ||
                !isfinite(gy[0]) || !isfinite(gy[1])) return 0;
            double cross = gx[0] * gy[1] - gy[0] * gx[1];
            double norms = (gx[0] * gx[0] + gy[0] * gy[0]) * (gx[1] * gx[1] + gy[1] * gy[1]);
            if (!(norms > 0) || !isfinite(norms) || cross * cross < 0.04 * norms) return 0;
            if (fabs(f[0]) <= 1e-5 && fabs(f[1]) <= 1e-5) {
                settled = 1;
                break;
            }
            x.x -= (f[0] * gy[1] - f[1] * gy[0]) / cross;
            x.y -= (gx[0] * f[1] - gx[1] * f[0]) / cross;
            if (!isfinite(x.x) || !isfinite(x.y) ||
                fabs(x.x - in[k].x) + fabs(x.y - in[k].y) > 4 * reach + 2) return 0;
        }
        if (!settled || fabs(x.x - in[k].x) + fabs(x.y - in[k].y) > 4 * reach + 2) return 0;
        result[k] = x;
    }
    double sign = 0;
    for (int k = 0; k < 4; k++) {
        vec2 a = result[k], b = result[(k + 1) & 3], c = result[(k + 2) & 3];
        double cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
        double original = (in[(k + 1) & 3].x - in[k].x) * (in[(k + 2) & 3].y - in[(k + 1) & 3].y) -
                          (in[(k + 1) & 3].y - in[k].y) * (in[(k + 2) & 3].x - in[(k + 1) & 3].x);
        if (!(vec_length(b.x - a.x, b.y - a.y) >= 6) || !isfinite(cross) || cross * original <= 0 ||
            (k && cross * sign <= 0)) return 0;
        sign = cross;
    }
    return 1;
}

static inline int inside_frame(const image_view *view, vec2 p) {
    return p.x >= 1.0 && p.y >= 1.0 && p.x <= view->w - 2.0 && p.y <= view->h - 2.0;
}

/* Observation domain in pixel-center coordinates, independent of the sampler's address guard. */
static inline int sample_is_observed(const image_view *im, double x, double y) {
    return x >= 0 && y >= 0 && x <= im->w - 1 && y <= im->h - 1;
}

static int compare_doubles(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Gauss-Jordan on an augmented 3x3 matrix, in place. */
static int solve_3x3(double a[3][4], double x[3]) {
    for (int p = 0; p < 3; p++) {
        int pivot = p;
        for (int r = p + 1; r < 3; r++) if (fabs(a[r][p]) > fabs(a[pivot][p])) pivot = r;
        if (fabs(a[pivot][p]) < 1e-12) return 0;
        if (pivot != p) for (int q = 0; q < 4; q++) { double w = a[p][q]; a[p][q] = a[pivot][q]; a[pivot][q] = w; }
        for (int r = 0; r < 3; r++) {
            if (r == p) continue;
            const double f = a[r][p] / a[p][p];
            for (int q = p; q < 4; q++) a[r][q] -= f * a[p][q];
        }
    }
    for (int r = 0; r < 3; r++) x[r] = a[r][3] / a[r][r];
    return 1;
}

/* Every side's final edge samples, kept for fits that need all four sides at once. */
typedef struct {
    int n[4];
    double x[4][NAPA_SIDE_SAMPLES], y[4][NAPA_SIDE_SAMPLES], w[4][NAPA_SIDE_SAMPLES];
} side_samples;

/* Weighted total-least-squares line through one side's samples moved by the radial map o (1 + kappa |o|^2 / scale^2)
 * about (cx, cy); returns the weighted squared residual in pixels. The map stretches a sample's offset from the line by
 * |J n|, its Jacobian along the line's normal, so with kappa a second pass divides each weight by that squared, using
 * the first pass's normal. Only a first-order measure: kappa must keep the map well clear of folding at the samples. */
static double side_line(const double *x, const double *y, const double *w, int n, double kappa, double cx, double cy,
                        double scale, double *mx, double *my, double *dx, double *dy) {
    double ax = 0, ay = 0, angle = 0, least = 0;
    for (int pass = 0; pass < (kappa != 0 ? 2 : 1); pass++) {
        const double nx = -sin(angle), ny = cos(angle);
        double sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0;
        for (int i = 0; i < n; i++) {
            const double ox = x[i] - cx, oy = y[i] - cy, grow = 1 + kappa * (ox * ox + oy * oy) / (scale * scale);
            const double px = ox * grow, py = oy * grow, along = 2 * kappa * (ox * nx + oy * ny) / (scale * scale);
            const double jx = grow * nx + along * ox, jy = grow * ny + along * oy, v = pass ? w[i] / (jx * jx + jy * jy) : w[i];
            sw += v, sx += v * px, sy += v * py;
            sxx += v * px * px, sxy += v * px * py, syy += v * py * py;
        }
        ax = sx / sw, ay = sy / sw;
        const double cxx = sxx - sw * ax * ax, cxy = sxy - sw * ax * ay, cyy = syy - sw * ay * ay;
        const double spread = sqrt((cxx - cyy) * (cxx - cyy) + 4 * cxy * cxy);
        least = 0.5 * (cxx + cyy - spread), angle = 0.5 * atan2(2 * cxy, cxx - cyy);
    }
    if (mx != NULL) *mx = ax + cx, *my = ay + cy, *dx = cos(angle), *dy = sin(angle);
    return least > 0 ? least : 0;
}

/* The same samples with four independent quadratics, the most a side can be explained without a shared lens. */
static int side_quadratic_residual(const double *x, const double *y, const double *w, int n, double *sse) {
    double mx, my, dx, dy, lo = HUGE_VAL, hi = -HUGE_VAL, a[3][4] = {{0}}, c[3];
    side_line(x, y, w, n, 0, 0, 0, 1, &mx, &my, &dx, &dy);
    for (int i = 0; i < n; i++) {
        const double u = (x[i] - mx) * dx + (y[i] - my) * dy;
        if (u < lo) lo = u;
        if (u > hi) hi = u;
    }
    const double span = hi > lo ? hi - lo : 1;
    for (int i = 0; i < n; i++) {
        const double u = ((x[i] - mx) * dx + (y[i] - my) * dy) / span, v = (y[i] - my) * dx - (x[i] - mx) * dy;
        const double b[3] = {1, u, u * u};
        for (int r = 0; r < 3; r++) {
            for (int q = 0; q < 3; q++) a[r][q] += w[i] * b[r] * b[q];
            a[r][3] += w[i] * b[r] * v;
        }
    }
    if (!solve_3x3(a, c)) return 0;
    for (int i = 0; i < n; i++) {
        const double u = ((x[i] - mx) * dx + (y[i] - my) * dy) / span, v = (y[i] - my) * dx - (x[i] - mx) * dy;
        const double e = v - c[0] - u * (c[1] + u * c[2]);
        *sse += w[i] * e * e;
    }
    return 1;
}

/* A side cut by the frame can't show its own bow near the cut, but a lens bends all four sides the same way. Find the
 * one radial term that straightens them together, about the image centre, and intersect the straightened sides. */
static int shared_lens_quad(const image_view *im, side_samples *s, const int side_clear[4], const vec2 in[4], double reach,
                            vec2 out[4]) {
    const double cx = 0.5 * im->w, cy = 0.5 * im->h, scale = 0.5 * (im->w > im->h ? im->w : im->h);
    double sse_quadratic = 0;
    for (int k = 0; k < 4; k++) {
        double mx, my, dx, dy, e[NAPA_SIDE_SAMPLES], sorted[NAPA_SIDE_SAMPLES];
        int kept = 0;
        for (int i = 0; i < s->n[k]; i++)
            if (s->w[k][i] > 0) s->x[k][kept] = s->x[k][i], s->y[k][kept] = s->y[k][i], s->w[k][kept] = s->w[k][i], kept++;
        if (kept < NAPA_LENS_MIN_SIDE_POINTS) return 0;
        side_line(s->x[k], s->y[k], s->w[k], kept, 0, 0, 0, 1, &mx, &my, &dx, &dy);
        for (int i = 0; i < kept; i++) sorted[i] = e[i] = (s->y[k][i] - my) * dx - (s->x[k][i] - mx) * dy;
        qsort(sorted, (size_t)kept, sizeof *sorted, compare_doubles);
        const double median = sorted[kept / 2];
        for (int i = 0; i < kept; i++) sorted[i] = fabs(e[i] - median);
        qsort(sorted, (size_t)kept, sizeof *sorted, compare_doubles);
        double limit = 3 * 1.4826 * sorted[kept / 2];
        if (limit < 0.35) limit = 0.35;
        int n = 0;
        for (int i = 0; i < kept; i++)
            if (fabs(e[i]) <= limit) s->x[k][n] = s->x[k][i], s->y[k][n] = s->y[k][i], s->w[k][n] = s->w[k][i], n++;
        if (n < NAPA_LENS_MIN_SIDE_POINTS || !side_quadratic_residual(s->x[k], s->y[k], s->w[k], n, &sse_quadratic)) return 0;
        s->n[k] = n;
    }
    /* A lens maps the whole frame one to one, so 1 + 3 kappa r^2 > 0 out to its corners. */
    enum { STEPS = 41 };
    const double corner2 = (cx * cx + cy * cy) / (scale * scale);
    double cost[STEPS];
    int best = 0;
    for (int g = 0; g < STEPS; g++) {
        const double kappa = -0.4 + 0.02 * g;
        cost[g] = HUGE_VAL;
        if (!(1 + 3 * kappa * corner2 > 0)) continue;
        cost[g] = 0;
        for (int k = 0; k < 4; k++) cost[g] += side_line(s->x[k], s->y[k], s->w[k], s->n[k], kappa, cx, cy, scale, NULL, NULL, NULL, NULL);
        if (cost[g] < cost[best]) best = g;
    }
    /* A least cost at the end of the range, or at the fold, locates no lens: it may lie beyond. */
    if (best == 0 || best == STEPS - 1 || !(cost[best - 1] < HUGE_VAL)) return 0;
    const double curve = cost[best - 1] - 2 * cost[best] + cost[best + 1];
    double kappa = -0.4 + 0.02 * best;
    if (curve > 0) kappa += 0.5 * (cost[best - 1] - cost[best + 1]) / curve * 0.02;
    double mx[4], my[4], dx[4], dy[4], sse = 0;
    for (int k = 0; k < 4; k++) sse += side_line(s->x[k], s->y[k], s->w[k], s->n[k], kappa, cx, cy, scale, &mx[k], &my[k], &dx[k], &dy[k]);
    /* Straight sides have nothing to gain, and a lens this model can't describe leaves the shared fit well behind. The
     * sides the frame didn't cut must gain too: a cut side's own bend can't vouch for itself. */
    double clear_straight = 0, clear_bent = 0;
    for (int k = 0; k < 4; k++) {
        if (!side_clear[k]) continue;
        clear_straight += side_line(s->x[k], s->y[k], s->w[k], s->n[k], 0, cx, cy, scale, NULL, NULL, NULL, NULL);
        clear_bent += side_line(s->x[k], s->y[k], s->w[k], s->n[k], kappa, cx, cy, scale, NULL, NULL, NULL, NULL);
    }
    const int samples = s->n[0] + s->n[1] + s->n[2] + s->n[3];
    if (!(fabs(kappa) >= NAPA_LENS_MIN_KAPPA) || !(sse <= (1 - NAPA_LENS_MIN_GAIN) * cost[20]) || !(sse <= NAPA_LENS_MAX_EXCESS * sse_quadratic) ||
        !((cost[20] - sse) * (samples - 9) >= NAPA_LENS_MIN_F * sse) || !(clear_straight > 0) ||
        !(clear_bent <= (1 - NAPA_LENS_MIN_GAIN) * clear_straight)) return 0;
    for (int k = 0; k < 4; k++) {
        const int p = (k + 3) & 3;
        const double cross = dx[p] * dy[k] - dy[p] * dx[k];
        if (fabs(cross) < 0.2) return 0;
        const double t = ((mx[k] - mx[p]) * dy[k] - (my[k] - my[p]) * dx[k]) / cross;
        /* Back through the lens: Newton on r (1 + kappa r^2 / scale^2) = |q| from r = |q| approaches the root from one
         * side while the map stays one to one; a corner past the fold has no preimage. */
        const double qx = mx[p] + t * dx[p] - cx, qy = my[p] + t * dy[p] - cy, rq = vec_length(qx, qy);
        double r = rq, step = HUGE_VAL;
        for (int iter = 0; iter < 30 && !(fabs(step) <= 1e-9 * (1 + rq)); iter++) {
            const double slope = 1 + 3 * kappa * r * r / (scale * scale);
            if (!(slope > 0)) return 0;
            step = (r * (1 + kappa * r * r / (scale * scale)) - rq) / slope, r -= step;
        }
        if (!(fabs(step) <= 1e-9 * (1 + rq)) || !(1 + 3 * kappa * r * r / (scale * scale) > 0)) return 0;
        const double ratio = rq > 0 ? r / rq : 1;
        out[k].x = cx + qx * ratio, out[k].y = cy + qy * ratio;
        if (!(fabs(out[k].x - in[k].x) + fabs(out[k].y - in[k].y) <= 4.0 * reach + 2.0)) return 0;
    }
    return 1;
}


/* Where the profile's area either side of the half level balances over one pixel each way. A level crossing read off
 * bilinear samples moves with a sharp edge's pixel phase, which on a side along the pixel grid doesn't average out. */
static double balanced_crossing(const uint32_t *prof, int K, double step, double c, double mid) {
    const double h = 1.0 / step, start = c;
    for (int it = 0; it < 3; it++) {
        const double a = c - h, b = c + h;
        if (!(a >= 0) || !(b <= K - 1)) return start;
        const int ja = (int)a, jb = (int)b;
        const double fa = a - ja, fb = b - jb;
        const double pa = (double)prof[ja] + ((double)prof[ja + (ja < K - 1)] - (double)prof[ja]) * fa;
        const double pb = (double)prof[jb] + ((double)prof[jb + (jb < K - 1)] - (double)prof[jb]) * fb;
        double area = 0, x0 = a, v0 = pa;
        for (int j = ja + 1; j <= jb; j++) {
            area += 0.5 * (v0 + (double)prof[j] - 2 * mid) * (j - x0);
            x0 = j, v0 = (double)prof[j];
        }
        area += 0.5 * (v0 + pb - 2 * mid) * (b - x0);
        if (!(pa - pb > 0)) return start;
        const double move = area / (pa - pb);
        c += move;
        if (fabs(move) < 1e-3) break;
    }
    return fabs(c - start) < NAPA_BALANCE_MAX_MOVE * h ? c : start;
}

/* The same line fit with outliers faded out instead of dropped at a limit, so a point near the limit can't flip the fit. */
static int fit_side_line_soft(const double px[], const double py[], const double wt[], int good, double reach,
                              double *lx, double *ly, double *dx, double *dy) {
    const double limit = NAPA_SOFT_LINE_SCALE * (1.0 + 0.1 * reach);
    double ct = 1, st = 0, mx = 0, my = 0;
    for (int pass = 0; pass < NAPA_SOFT_LINE_PASSES; pass++) {
        double sw = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
        double w[NAPA_SIDE_SAMPLES];
        for (int i = 0; i < good; i++) {
            double fall = 1;
            if (pass > 0) {
                const double dist = ((px[i] - mx) * (-st) + (py[i] - my) * ct) / limit;
                fall = 1 / (1 + dist * dist * dist * dist);
            }
            w[i] = wt[i] * fall;
            sw += w[i], sx += w[i] * px[i], sy += w[i] * py[i];
        }
        if (sw <= 0) return 0;
        mx = sx / sw, my = sy / sw;
        for (int i = 0; i < good; i++) {
            const double qx = px[i] - mx, qy = py[i] - my;
            sxx += w[i] * qx * qx, syy += w[i] * qy * qy, sxy += w[i] * qx * qy;
        }
        const double spread = sxx - syy, r = sqrt(spread * spread + 4 * sxy * sxy);
        ct = 1, st = 0;
        if (r > 0) {
            if (spread >= 0) ct = sqrt(0.5 * (1 + spread / r)), st = sxy / (r * ct);
            else st = copysign(sqrt(0.5 * (1 - spread / r)), sxy), ct = sxy / (r * st);
        }
    }
    *lx = mx, *ly = my, *dx = ct, *dy = st;
    return 1;
}

/* ---------------------------------------------------------------- lens */

/* Brown-Conrady distortion of the normalized point (a, b): the distorted point (x, y) and, with J, its derivatives
 * (J[0]: dx/da, dx/db; J[1]: dy/da, dy/db). Returns 0 where the rational terms' denominator isn't positive.
 * The flags only skip work: napa_set_lens sets rational or prism whenever those coefficients aren't all zero,
 * so the Jacobian's prism terms, left ungated, are zero without them. */
static NAPA_FORCE_INLINE int bc_distort(const napa_lens *L, double a, double b, double *x, double *y, double J[2][2]) {
    const double *k = L->k, r2 = a * a + b * b;
    double num = 1 + r2 * (k[0] + r2 * (k[1] + r2 * k[4])), den = 1, radial = num;
    if (L->rational) den = 1 + r2 * (k[5] + r2 * (k[6] + r2 * k[7])), radial = num / den;
    *x = a * radial + 2 * k[2] * a * b + k[3] * (r2 + 2 * a * a);
    *y = b * radial + k[2] * (r2 + 2 * b * b) + 2 * k[3] * a * b;
    if (L->prism) *x += r2 * (k[8] + r2 * k[9]), *y += r2 * (k[10] + r2 * k[11]);
    if (J != NULL) {
        const double dnum = k[0] + r2 * (2 * k[1] + 3 * r2 * k[4]), dden = k[5] + r2 * (2 * k[6] + 3 * r2 * k[7]);
        const double dR = L->rational ? (dnum * den - num * dden) / (den * den) : dnum; /* d radial / d r2 */
        const double dsu = k[8] + 2 * r2 * k[9], dsv = k[10] + 2 * r2 * k[11];
        J[0][0] = radial + 2 * a * a * dR + 2 * k[2] * b + 6 * k[3] * a + 2 * a * dsu;
        J[0][1] = 2 * a * b * dR + 2 * k[2] * a + 2 * k[3] * b + 2 * b * dsu;
        J[1][0] = 2 * a * b * dR + 2 * k[2] * a + 2 * k[3] * b + 2 * a * dsv;
        J[1][1] = radial + 2 * b * b * dR + 6 * k[2] * b + 2 * k[3] * a + 2 * b * dsv;
    }
    return den > 0;
}

/* The pixel where the lens images a camera ray (any length, pointing into the scene); 0 if it can't. With D, also the
 * pixel's derivatives by the ray (d pixel x / d r, then d pixel y / d r). */
static NAPA_FORCE_INLINE int lens_project_d(const napa_lens *L, const double r[3], vec2 *p, double D[2][3]) {
    const double *k = L->k;
    double x = 0, y = 0;
    if (L->model == NAPA_LENS_FISHEYE) {
        const double rho = sqrt(r[0] * r[0] + r[1] * r[1]);
        double g, dg[3];
        if (D != NULL && r[2] > 0 && rho < 1e-4 * r[2]) {
            /* Near the axis, g = td / rho = (1 + (k1 - 1/3) rho^2 / z^2) / z to within (rho / z)^4. */
            const double iz = 1 / r[2], c1 = k[0] - 1.0 / 3, u = rho * rho * iz * iz;
            g = iz * (1 + c1 * u);
            dg[0] = 2 * c1 * r[0] * iz * iz * iz, dg[1] = 2 * c1 * r[1] * iz * iz * iz, dg[2] = -iz * iz * (1 + 3 * c1 * u);
        } else if (rho > 0) {
            const double t = atan2(rho, r[2]), t2 = t * t;
            const double td = t * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))));
            g = td / rho;
            if (D != NULL) {
                /* theta = atan2(rho, z): d theta = (z d rho - rho dz) / (rho^2 + z^2) */
                const double dtd = 1 + t2 * (3 * k[0] + t2 * (5 * k[1] + t2 * (7 * k[2] + t2 * 9 * k[3])));
                const double n2 = rho * rho + r[2] * r[2], a = dtd / (rho * rho * n2), c = td / (rho * rho * rho);
                dg[0] = r[0] * (a * r[2] - c), dg[1] = r[1] * (a * r[2] - c), dg[2] = -a * rho * rho;
            }
        } else if (!(r[2] > 0) || D != NULL) {
            return 0;
        } else {
            g = 0, dg[0] = dg[1] = dg[2] = 0;
        }
        x = g * r[0], y = g * r[1];
        if (D != NULL)
            for (int j = 0; j < 3; j++) {
                const double dx = r[0] * dg[j] + (j == 0 ? g : 0), dy = r[1] * dg[j] + (j == 1 ? g : 0);
                D[0][j] = L->fx * dx + L->skew * dy, D[1][j] = L->fy * dy;
            }
    } else {
        if (!(r[2] > 0)) return 0;
        const double iz = 1 / r[2], a = r[0] * iz, b = r[1] * iz;
        if (!(a * a + b * b < 1e12)) return 0;
        double J[2][2];
        /* Projection keeps OpenCV's value even where the rational terms' denominator isn't positive; only lens_ray,
         * inverting the lens, rejects such points. */
        (void)bc_distort(L, a, b, &x, &y, D != NULL ? J : NULL);
        if (D != NULL) {
            /* The derivatives by (a, b), then (a, b) by the ray. */
            const double px_a = L->fx * J[0][0] + L->skew * J[1][0], px_b = L->fx * J[0][1] + L->skew * J[1][1];
            const double py_a = L->fy * J[1][0], py_b = L->fy * J[1][1];
            D[0][0] = px_a * iz, D[0][1] = px_b * iz, D[0][2] = -(px_a * a + px_b * b) * iz;
            D[1][0] = py_a * iz, D[1][1] = py_b * iz, D[1][2] = -(py_a * a + py_b * b) * iz;
        }
    }
    p->x = L->fx * x + L->skew * y + L->cx, p->y = L->fy * y + L->cy;
    return isfinite(p->x) && isfinite(p->y);
}

static int lens_project(const napa_lens *L, const double r[3], vec2 *p) { return lens_project_d(L, r, p, NULL); }

/* The camera ray a pixel sees, by Newton's method from the distorted point; 0 if it doesn't settle or the lens folds there. */
static int lens_ray(const napa_lens *L, vec2 p, double r[3]) {
    const double *k = L->k, yd = (p.y - L->cy) / L->fy, xd = (p.x - L->cx - L->skew * yd) / L->fx;
    if (L->model == NAPA_LENS_FISHEYE) {
        const double td = vec_length(xd, yd);
        double t = td < 3.0 ? td : 3.0, f = 0;
        if (!(td > 1e-12)) {
            r[0] = 0, r[1] = 0, r[2] = 1;
            return td >= 0;
        }
        for (int i = 0; i < 30; i++) {
            const double t2 = t * t;
            f = t * (1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3])))) - td;
            const double g = 1 + t2 * (3 * k[0] + t2 * (5 * k[1] + t2 * (7 * k[2] + t2 * 9 * k[3])));
            if (!(g > 0)) return 0;
            const double step = f / g;
            t -= step;
            if (!(t > 0 && t < 3.14159265358979)) return 0;
            if (fabs(step) < 1e-14) break;
        }
        if (!(fabs(f) < 1e-9)) return 0;
        const double s = sin(t) / td;
        r[0] = xd * s, r[1] = yd * s, r[2] = cos(t);
        return 1;
    }
    double x = xd, y = yd;
    for (int i = 0; i < 30; i++) {
        double u, v, J[2][2];
        if (!bc_distort(L, x, y, &u, &v, J)) return 0;
        u -= xd, v -= yd;
        const double ux = J[0][0], uy = J[0][1], vx = J[1][0], vy = J[1][1], det = ux * vy - uy * vx;
        if (!(det > 0)) return 0;
        const double sx = (u * vy - v * uy) / det, sy = (v * ux - u * vx) / det;
        x -= sx, y -= sy;
        if (!isfinite(x) || !isfinite(y)) return 0;
        if (fabs(sx) + fabs(sy) < 1e-14) break;
        if (i == 29 && !(fabs(u) + fabs(v) < 1e-9)) return 0;
    }
    r[0] = x, r[1] = y, r[2] = 1;
    return 1;
}

static int lens_to_plane(const lens_frame *f, const double r[3], vec2 *q) {
    const double z = r[0] * f->e[2][0] + r[1] * f->e[2][1] + r[2] * f->e[2][2];
    if (!(z > 0.05 * sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]))) return 0;
    q->x = f->scale * (r[0] * f->e[0][0] + r[1] * f->e[0][1] + r[2] * f->e[0][2]) / z;
    q->y = f->scale * (r[0] * f->e[1][0] + r[1] * f->e[1][1] + r[2] * f->e[1][2]) / z;
    return 1;
}

static int lens_from_plane(const lens_frame *f, double x, double y, vec2 *p) {
    double r[3];
    for (int i = 0; i < 3; i++) r[i] = f->e[2][i] + (x * f->e[0][i] + y * f->e[1][i]) * f->inv_scale;
    return lens_project(f->L, r, p);
}

/* The same with the pixel's derivatives by the plane: x by x, x by y, y by x, y by y. */
static int lens_from_plane_d(const lens_frame *f, double x, double y, vec2 *p, double J[4]) {
    double r[3], D[2][3];
    for (int i = 0; i < 3; i++) r[i] = f->e[2][i] + (x * f->e[0][i] + y * f->e[1][i]) * f->inv_scale;
    if (!lens_project_d(f->L, r, p, D)) return 0;
    for (int i = 0; i < 2; i++) {
        J[2 * i] = (D[i][0] * f->e[0][0] + D[i][1] * f->e[0][1] + D[i][2] * f->e[0][2]) * f->inv_scale;
        J[2 * i + 1] = (D[i][0] * f->e[1][0] + D[i][1] * f->e[1][1] + D[i][2] * f->e[1][2]) * f->inv_scale;
    }
    return 1;
}

static int lens_frame_build(const napa_lens *L, const vec2 in[4], lens_frame *f, vec2 plane[4]) {
    double ray[4][3], m[3] = {0, 0, 0};
    for (int k = 0; k < 4; k++) {
        if (!lens_ray(L, in[k], ray[k])) return 0;
        const double n = sqrt(ray[k][0] * ray[k][0] + ray[k][1] * ray[k][1] + ray[k][2] * ray[k][2]);
        for (int i = 0; i < 3; i++) m[i] += ray[k][i] / n;
    }
    double n = sqrt(m[0] * m[0] + m[1] * m[1] + m[2] * m[2]);
    if (!(n > 0)) return 0;
    for (int i = 0; i < 3; i++) f->e[2][i] = m[i] / n;
    const double *z = f->e[2];
    double x[3] = {1 - z[0] * z[0], -z[0] * z[1], -z[0] * z[2]};
    n = sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
    if (!(n > 0.1)) return 0;
    for (int i = 0; i < 3; i++) f->e[0][i] = x[i] / n;
    f->e[1][0] = z[1] * f->e[0][2] - z[2] * f->e[0][1];
    f->e[1][1] = z[2] * f->e[0][0] - z[0] * f->e[0][2];
    f->e[1][2] = z[0] * f->e[0][1] - z[1] * f->e[0][0];
    f->L = L, f->scale = 1, f->inv_scale = 1;
    vec2 c;
    double J[4];
    if (!lens_from_plane_d(f, 0, 0, &c, J)) return 0;
    const double area = J[0] * J[3] - J[1] * J[2];
    if (!(area > 0)) return 0;
    f->scale = sqrt(area), f->inv_scale = 1 / f->scale;
    for (int k = 0; k < 4; k++)
        if (!lens_to_plane(f, ray[k], &plane[k])) return 0;
    return 1;
}

/* How far the lens bows the sides between the corners `in` (pixels, at the middle of the side); -1 if it can't image one. */
static double lens_bow(const lens_frame *f, const vec2 in[4], const vec2 plane[4]) {
    double bow = 0;
    for (int k = 0; k < 4; k++) {
        const vec2 a = plane[k], b = plane[(k + 1) & 3];
        vec2 m;
        if (!lens_from_plane(f, 0.5 * (a.x + b.x), 0.5 * (a.y + b.y), &m)) return -1;
        const double d = vec_length(m.x - 0.5 * (in[k].x + in[(k + 1) & 3].x), m.y - 0.5 * (in[k].y + in[(k + 1) & 3].y));
        if (d > bow) bow = d;
    }
    return bow;
}

static int same_corners(const vec2 a[4], const vec2 b[4]) { return memcmp(a, b, 4 * sizeof(vec2)) == 0; }

static int lens_memo_near(const lens_memo *m, const vec2 in[4], double straight) {
    if (!(m->bow < 0.5 * straight)) return 0;
    double moved = 0;
    for (int k = 0; k < 4; k++) moved = fmax(moved, fabs(in[k].x - m->key[k].x) + fabs(in[k].y - m->key[k].y));
    return moved < NAPA_LENS_MEMO_NEAR_PX;
}

/* The tag view for corners `in`, with their places in its plane. Returns 0 where the lens leaves every side straight to
 * within `straight` pixels: pixels serve as well there and cost less. The detector's memo answers the questions a
 * candidate's steps ask in turn: the same corners again, the corners the last lens fit returned (already in its plane),
 * and nearly the same corners where the sides were far straighter than this asks. */
static int lens_frame_init(const napa_lens *L, const vec2 in[4], lens_frame *f, vec2 plane[4], double straight) {
    lens_query *replay = L->replay;
    if (replay != NULL && !replay->queried) {
        memcpy(replay->first, in, sizeof replay->first);
        replay->straight = straight;
        replay->queried = 1;
    }
    lens_memo *m = L->memo;
    if (m != NULL && m->valid) {
        if (same_corners(in, m->key)) {
            if (!(m->bow >= straight)) return 0;
            *f = m->f;
            memcpy(plane, m->plane, sizeof m->plane);
            return 1;
        }
        if (m->chained && same_corners(in, m->next)) {
            const double bow = lens_bow(&m->f, in, m->next_plane);
            if (bow < 0) {
                m->valid = 0;
                return 0;
            }
            /* The fit's result becomes the memo's key, in the same view; quad_map_init's departure is redone. */
            memcpy(m->key, in, sizeof m->key);
            memcpy(m->plane, m->next_plane, sizeof m->plane);
            m->bow = bow;
            m->chained = 0;
            m->departure = -1;
            if (!(bow >= straight)) return 0;
            *f = m->f;
            memcpy(plane, m->plane, sizeof m->plane);
            return 1;
        }
        if (lens_memo_near(m, in, straight)) return 0;
    }
    lens_frame g;
    vec2 q[4];
    const int built = lens_frame_build(L, in, &g, q);
    const double bow = built ? lens_bow(&g, in, q) : -1;
    if (m != NULL) {
        m->valid = bow >= 0;
        m->chained = 0;
        if (m->valid) {
            memcpy(m->key, in, sizeof m->key);
            memcpy(m->plane, q, sizeof q);
            m->bow = bow;
            m->f = g;
            m->departure = -1;
        }
    }
    if (!(bow >= straight)) return 0;
    *f = g;
    memcpy(plane, q, sizeof q);
    return 1;
}

/* After a lens fit from corners `in` in view f: its result, already in f's plane, for the next step to start from. */
static void lens_memo_chain(const lens_frame *f, const vec2 in[4], const vec2 out[4], const vec2 plane_out[4]) {
    lens_memo *m = f->L->memo;
    if (m == NULL || !m->valid || !same_corners(in, m->key)) return;
    memcpy(m->next, out, sizeof m->next);
    memcpy(m->next_plane, plane_out, sizeof m->next_plane);
    m->chained = 1;
}

/* One side as the lens draws it: at knots about NAPA_LENS_KNOT_PX apart, the pixel, its rate along the side, the side's
 * pixel normal there (oriented like the caller's), and the plane offset per pixel moved along that normal. Profiles
 * between knots interpolate them (cubic Hermite for the position), which costs far less than projecting every profile and
 * is exact to well under a thousandth of a pixel. */
enum { NAPA_LENS_KNOTS = 33 };
typedef struct {
    int m;
    vec2 p[NAPA_LENS_KNOTS], dp[NAPA_LENS_KNOTS];
    double n[NAPA_LENS_KNOTS][4]; /* normal x, y; plane offset x, y per pixel along it */
    unsigned char ok[NAPA_LENS_KNOTS]; /* 0 where the lens folds */
    double sx, sy;                /* the side's unit direction in the plane */
} lens_side;

static NAPA_NOINLINE int lens_side_init(const lens_frame *f, vec2 a, vec2 b, double pixel_len, double cnx, double cny, lens_side *ls) {
    const double ex = b.x - a.x, ey = b.y - a.y, len = vec_length(ex, ey);
    int m = (int)(pixel_len / NAPA_LENS_KNOT_PX) + 2;
    if (m > NAPA_LENS_KNOTS) m = NAPA_LENS_KNOTS;
    if (!(len > 0)) return 0;
    ls->m = m, ls->sx = ex / len, ls->sy = ey / len;
    for (int i = 0; i < m; i++) {
        const double t = (double)i / (m - 1);
        double J[4];
        if (!lens_from_plane_d(f, a.x + ex * t, a.y + ey * t, &ls->p[i], J)) return 0;
        ls->dp[i].x = J[0] * ex + J[1] * ey, ls->dp[i].y = J[2] * ex + J[3] * ey;
        /* Square to the drawn side, and back to the plane through the inverse of J. */
        const double det = J[0] * J[3] - J[1] * J[2], tx = J[0] * ls->sx + J[1] * ls->sy, ty = J[2] * ls->sx + J[3] * ls->sy;
        const double tl = sqrt(tx * tx + ty * ty);
        ls->ok[i] = det > 0 && tl > 0;
        if (!ls->ok[i]) continue;
        double mx = -ty / tl, my = tx / tl;
        if (mx * cnx + my * cny < 0) mx = -mx, my = -my;
        ls->n[i][0] = mx, ls->n[i][1] = my, ls->n[i][2] = (J[3] * mx - J[1] * my) / det, ls->n[i][3] = (J[0] * my - J[2] * mx) / det;
    }
    return 1;
}

/* A profile across the side at t (0 to 1 along it): the pixel there, the side's pixel normal there, and the plane offset
 * per pixel moved along that normal. */
static inline int lens_profile(const lens_side *ls, double t, vec2 *b, double *nx, double *ny, double *back_x, double *back_y) {
    const double g = t * (ls->m - 1);
    int i = (int)g;
    if (i < 0) i = 0;
    if (i > ls->m - 2) i = ls->m - 2;
    if (!ls->ok[i] || !ls->ok[i + 1]) return 0;
    const double s = g - i, step = 1.0 / (ls->m - 1), s2 = s * s, s3 = s2 * s;
    const double h00 = 2 * s3 - 3 * s2 + 1, h10 = (s3 - 2 * s2 + s) * step, h01 = 3 * s2 - 2 * s3, h11 = (s3 - s2) * step;
    b->x = h00 * ls->p[i].x + h10 * ls->dp[i].x + h01 * ls->p[i + 1].x + h11 * ls->dp[i + 1].x;
    b->y = h00 * ls->p[i].y + h10 * ls->dp[i].y + h01 * ls->p[i + 1].y + h11 * ls->dp[i + 1].y;
    const double *u = ls->n[i], *v = ls->n[i + 1];
    *nx = u[0] + s * (v[0] - u[0]), *ny = u[1] + s * (v[1] - u[1]);
    *back_x = u[2] + s * (v[2] - u[2]), *back_y = u[3] + s * (v[3] - u[3]);
    return 1;
}

/* Every profile of one pass along a side, worked out before its samples are read: where it crosses the side in the plane
 * (q) and in pixels (b), its pixel normal, the plane offset per pixel along it, and its 16.16 fixed-point step. */
typedef struct {
    vec2 q[NAPA_SIDE_SAMPLES], b[NAPA_SIDE_SAMPLES], n[NAPA_SIDE_SAMPLES], back[NAPA_SIDE_SAMPLES];
    int32_t ix[NAPA_SIDE_SAMPLES], iy[NAPA_SIDE_SAMPLES];
    unsigned char ok[NAPA_SIDE_SAMPLES];
} lens_profile_set;

static NAPA_NOINLINE void lens_profiles(const lens_side *ls, vec2 a, vec2 b, double margin, double dt, int np, double step, lens_profile_set *set) {
    for (int i = 0; i < np; i++) {
        const double t = margin + dt * (i + 0.5);
        set->q[i].x = a.x + (b.x - a.x) * t, set->q[i].y = a.y + (b.y - a.y) * t;
        set->ok[i] = (unsigned char)lens_profile(ls, t, &set->b[i], &set->n[i].x, &set->n[i].y, &set->back[i].x, &set->back[i].y);
        if (!set->ok[i]) continue;
        const double sx = set->n[i].x * step * 65536.0, sy = set->n[i].y * step * 65536.0;
        set->ix[i] = (int32_t)(sx < 0 ? sx - 0.5 : sx + 0.5), set->iy[i] = (int32_t)(sy < 0 ? sy - 0.5 : sy + 0.5);
    }
}

/* Nearest falling midpoint crossing; equal distances retain the first crossing. */
static double nearest_midpoint_crossing(const uint32_t *prof, int K, int jl, int jr, double mid, double center) {
    double best_c = -1, best_d = 1e9;
    /* prof holds fixed-point grey levels in [0, 255 * 2^24], which a double holds exactly, so for an entry p the tests
     * (double)p >= mid and (double)p < mid are p >= ceil(mid) and p < ceil(mid): scan in integers and convert only a
     * found crossing. A mid outside the int64 range (or NaN) has no level a profile falls through. */
    if (!(mid >= -9223372036854775808.0 && mid < 9223372036854775808.0)) return -1;
    /* ceil(mid) without libm: truncation toward zero already is it below zero. */
    int64_t level = (int64_t)mid;
    if ((double)level < mid) level++;
    for (int j = jl - 1; j <= jr && j + 1 < K; j++) {
        if (j < 0 || !(prof[j] >= level && prof[j + 1] < level)) continue;
        double c = j + ((double)prof[j] - mid) / (double)(prof[j] - prof[j + 1]);
        double d = fabs(c - center);
        if (d < best_d) best_d = d, best_c = c;
    }
    return best_c;
}

/* A partial profile can locate a measured intensity crossing without observing the gradient's whole
 * tail. Only use image-supported samples, including every sample the existing balance correction reads.
 * The caller supplies a midpoint measured from the tag's visible black/white cells. */
static int observed_profile_edge(const image_view *im, const uint32_t *prof, int K, vec2 base, vec2 normal,
                                 double r_out, double step, double mid, double min_edge,
                                 double *position, double *weight) {
    int lo = K, hi = -1;
    for (int j = 0; j < K; j++) {
        const double o = -r_out + j * step;
        if (sample_is_observed(im, base.x + normal.x * o, base.y + normal.y * o)) {
            if (lo == K) lo = j;
            hi = j;
        }
    }
    if (lo >= hi) return 0;
    mid *= 16777216.0;
    double crossing = nearest_midpoint_crossing(prof + lo, hi - lo + 1, 1, hi - lo - 1,
                                                mid, r_out / step - lo);
    /* The balance estimator needs one observed pixel on each side; a bracket alone is insufficient. */
    if (!(crossing >= 0) || crossing < 1.0 / step || crossing + 1.0 / step > hi - lo) return 0;
    const int j = lo + (int)crossing;
    const double strength = ((double)prof[j] - prof[j + 1]) / 16777216.0;
    /* Same derivative-strength requirement as the ordinary central difference, over one step. */
    if (!(strength >= 0.25 * min_edge * step)) return 0;
    crossing = lo + balanced_crossing(prof + lo, hi - lo + 1, step, crossing, mid);
    *position = -r_out + crossing * step;
    *weight = 2 * strength;
    return 1;
}

/* Rank falling two-plateau fits of an initial profile by their reduction
 * in squared residuals: n_left*n_right/K * (white-black)^2. This ranks
 * splits; it does not certify a dark landing. A sharp sampled step's
 * central difference equals its plateau amplitude, so the existing
 * gradient-strength gate applies to the fitted amplitude too. The original
 * gradient-lobe centroid still supplies the subpixel location. */
static int initial_plateau_peak(const uint32_t *prof, int K, double min_drop) {
#ifdef NAPA_SSE2
    if (K == 11) {
        /* 5 symmetric pairs (1,10), (2,9), (3,8), (4,7), (5,6) share denoms {10,18,24,28,30}.
         * Since drops are exact integers < 2^40, the larger drop strictly wins within each pair
         * (smaller index on tie), cutting divisions from 5 unconditional divpd to at most 3. */
        double b[11];
        int64_t sum = 0;
        for (int j = 0; j < 11; j++) b[j] = (double)sum, sum += prof[j];
        const __m128d zero = _mm_setzero_pd(), total = _mm_set1_pd((double)sum), k11 = _mm_set1_pd(11.0);
        const __m128d least = _mm_set1_pd(min_drop);
        const __m128d d_lo0 = _mm_sub_pd(_mm_mul_pd(_mm_loadu_pd(b + 1), k11), _mm_mul_pd(total, _mm_set_pd(2.0, 1.0)));
        const __m128d d_hi0 = _mm_sub_pd(_mm_mul_pd(_mm_set_pd(b[9], b[10]), k11), _mm_mul_pd(total, _mm_set_pd(9.0, 10.0)));
        const __m128d d_lo1 = _mm_sub_pd(_mm_mul_pd(_mm_loadu_pd(b + 3), k11), _mm_mul_pd(total, _mm_set_pd(4.0, 3.0)));
        const __m128d d_hi1 = _mm_sub_pd(_mm_mul_pd(_mm_set_pd(b[7], b[8]), k11), _mm_mul_pd(total, _mm_set_pd(7.0, 8.0)));
        const __m128d d_lo2 = _mm_sub_pd(_mm_mul_pd(_mm_set_sd(b[5]), k11), _mm_mul_pd(total, _mm_set_sd(5.0)));
        const __m128d d_hi2 = _mm_sub_pd(_mm_mul_pd(_mm_set_sd(b[6]), k11), _mm_mul_pd(total, _mm_set_sd(6.0)));
        const __m128d p0 = _mm_set_pd(18.0, 10.0), p1 = _mm_set_pd(28.0, 24.0), p2 = _mm_set_pd(1.0, 30.0);
        const __m128d dm0 = _mm_max_pd(d_lo0, d_hi0), dm1 = _mm_max_pd(d_lo1, d_hi1), dm2 = _mm_max_pd(d_lo2, d_hi2);
        const __m128d k0 = _mm_andnot_pd(_mm_cmplt_pd(dm0, _mm_mul_pd(least, p0)), _mm_cmpgt_pd(dm0, zero));
        const __m128d k1 = _mm_andnot_pd(_mm_cmplt_pd(dm1, _mm_mul_pd(least, p1)), _mm_cmpgt_pd(dm1, zero));
        const __m128d k2 = _mm_andnot_pd(_mm_cmplt_pd(dm2, _mm_mul_pd(least, p2)), _mm_cmpgt_pd(dm2, zero));
        const int m0 = _mm_movemask_pd(k0), m1 = _mm_movemask_pd(k1), m2 = _mm_movemask_pd(k2) & 1;
        if (!(m0 | m1 | m2)) return -1;
        const __m128d s0 = m0 ? _mm_and_pd(k0, _mm_div_pd(_mm_mul_pd(dm0, dm0), p0)) : zero;
        const __m128d s1 = m1 ? _mm_and_pd(k1, _mm_div_pd(_mm_mul_pd(dm1, dm1), p1)) : zero;
        const __m128d s2 = m2 ? _mm_and_pd(k2, _mm_div_sd(_mm_mul_sd(dm2, dm2), p2)) : zero;
        __m128d best = _mm_max_pd(_mm_max_pd(s0, s1), s2);
        best = _mm_max_pd(best, _mm_unpackhi_pd(best, best));
        best = _mm_unpacklo_pd(best, best);
        unsigned ties = 0;
        const int w0 = _mm_movemask_pd(_mm_cmpeq_pd(s0, best));
        const int w1 = _mm_movemask_pd(_mm_cmpeq_pd(s1, best));
        const int w2 = _mm_movemask_pd(_mm_cmpeq_pd(s2, best)) & 1;
        if (w0) {
            const int hi = _mm_movemask_pd(_mm_cmpgt_pd(d_hi0, d_lo0));
            if (w0 & 1) ties |= 1u << ((hi & 1) ? 10 : 1);
            if (w0 & 2) ties |= 1u << ((hi & 2) ? 9 : 2);
        }
        if (w1) {
            const int hi = _mm_movemask_pd(_mm_cmpgt_pd(d_hi1, d_lo1));
            if (w1 & 1) ties |= 1u << ((hi & 1) ? 8 : 3);
            if (w1 & 2) ties |= 1u << ((hi & 2) ? 7 : 4);
        }
        if (w2) ties |= 1u << (_mm_comigt_sd(d_hi2, d_lo2) ? 6 : 5);
        const int split = napa_ctz64(ties);
        int peak = split - 1;
        if (peak < 1) peak = 1;
        if (split > 1 && peak < 9 && (int64_t)prof[peak] - prof[peak + 2] > (int64_t)prof[peak - 1] - prof[peak + 1]) peak++;
        return peak;
    }
    if (K < 16) {
        double before[17];
        int64_t sum = 0;
        for (int j = 0; j < K; j++) before[j] = (double)sum, sum += prof[j];
        before[K] = (double)sum;
        const __m128d zero = _mm_setzero_pd(), total = _mm_set1_pd((double)sum), size = _mm_set1_pd((double)K);
        const __m128d least = _mm_set1_pd(min_drop);
        __m128d scores[8], best = zero;
        for (int j = 1, p = 0; j < K; j += 2, p++) {
            const double second = j + 1 < K ? (double)((j + 1) * (K - j - 1)) : 1.0;
            const __m128d product = _mm_set_pd(second, (double)(j * (K - j)));
            const __m128d drop = _mm_sub_pd(_mm_mul_pd(_mm_loadu_pd(before + j), size),
                                            _mm_mul_pd(total, _mm_set_pd(j + 1, j)));
            const __m128d kept = _mm_andnot_pd(_mm_cmplt_pd(drop, _mm_mul_pd(least, product)), _mm_cmpgt_pd(drop, zero));
            scores[p] = _mm_movemask_pd(kept) ? _mm_and_pd(kept, _mm_div_pd(_mm_mul_pd(drop, drop), product)) : zero;
            best = _mm_max_pd(best, scores[p]);
        }
        best = _mm_max_pd(best, _mm_unpackhi_pd(best, best));
        if (!(_mm_cvtsd_f64(best) > 0)) return -1;
        best = _mm_unpacklo_pd(best, best);
        unsigned first = 0;
        for (int j = 1, p = 0; j < K; j += 2, p++) first |= (unsigned)_mm_movemask_pd(_mm_cmpeq_pd(scores[p], best)) << j;
        const int split = napa_ctz64(first);
        int peak = split - 1;
        if (peak < 1) peak = 1;
        if (split > 1 && peak < K - 2 && (int64_t)prof[peak] - prof[peak + 2] > (int64_t)prof[peak - 1] - prof[peak + 1]) peak++;
        return peak;
    }
#endif
    int64_t total = 0, left = 0, right = 0;
    for (int j = 0; j < K; j++) total += prof[j];
    double best_score = 0;
    int split = -1;
    /* Splits j and K-j have the same divisor. Only the larger positive drop
     * can win, with the earlier split winning ties. At eleven 8.24 samples
     * these integer drops are below 2^40, so distinct positive drops still
     * have distinct squared scores when divided by the same product. */
    for (int j = 1; j <= K / 2; j++) {
        left += prof[j - 1];
        right += prof[K - j];
        const int64_t a = left * K - total * j, b = total * j - right * K;
        const int at = a >= b ? j : K - j;
        const double drop = (double)(a >= b ? a : b);
        const double product = j * (K - j);
        if (drop <= 0 || drop < min_drop * product) continue;
        const double score = drop * drop / product;
        if (score > best_score || (score == best_score && at < split)) {
            best_score = score;
            split = at;
        }
    }
    if (split < 0) return -1;
    int peak = split - 1;
    if (peak < 1) peak = 1;
    if (split > 1 && peak < K - 2 && (int64_t)prof[peak] - prof[peak + 2] > (int64_t)prof[peak - 1] - prof[peak + 1]) peak++;
    return peak;
}

static int prefer_coarse_grid(const image_view *im, const vec2 first[4], const vec2 strong[4],
                              int min_contrast);

/* A projected corner can leave too few of the scheduled edge profiles on the sensor.
 * Clip the side parameter against the rectangle where both ends of the normal profile
 * are observable. When only one or two scheduled profiles are visible, distribute the samples along that observed span.
 * With no observable scheduled profile, retain the normal treatment of a cut edge. */
static NAPA_NOINLINE void space_visible_profiles(const image_view *im, vec2 a, vec2 b, double nx, double ny,
                                                 double outer, double inner, double length, int initial,
                                                 int count, double *margin, double *step) {
    double lo = *margin, hi = 1 - lo;
    for (int axis = 0; axis < 2; axis++) {
        double start = axis ? a.y : a.x;
        double delta = (axis ? b.y : b.x) - start;
        double normal = axis ? ny : nx;
        double lower = fmax(normal * outer, -normal * inner);
        double upper = (axis ? im->h : im->w) - 1 + fmin(normal * outer, -normal * inner);
        if (delta == 0) {
            if (start < lower || start > upper) return;
        } else {
            double from = (lower - start) / delta, to = (upper - start) / delta;
            lo = fmax(lo, fmin(from, to));
            hi = fmin(hi, fmax(from, to));
        }
    }
    if ((hi - lo) * length < 3) return;
    if (initial) {
        double first = ceil((lo - *margin) / *step - .5);
        double last = floor((hi - *margin) / *step - .5);
        if (last < first || last - first >= 2) return;
    }
    *margin = lo;
    *step = (hi - lo) / count;
}

/* Fit each side to the outer border edge searched from r_out outside to r_in inside the given quad. Sides taken
 * from the frame edge instead are added to *frame_sides (bit k: side k, from in[k] to in[k + 1]); with frame_sides
 * NULL, a side with no edge fails the fit. outermost: 0 refinement, 1 initial fit, 2 coarse initial fit. */
#if defined(NAPA_SSSE3_DISPATCH) && !defined(_MSC_VER) && defined(__x86_64__)
__attribute__((target("sse4.1")))
static NAPA_NOINLINE uint32_t profile_grad_sse41(const uint32_t *prof, uint32_t *g, int K) {
    __m128i max_g = _mm_setzero_si128();
    for (int j = 1;; j += 4) {
        if (j > K - 5) j = K - 5;
        const __m128i before = _mm_loadu_si128((const __m128i *)(prof + j - 1));
        const __m128i after = _mm_loadu_si128((const __m128i *)(prof + j + 1));
        const __m128i gradient = _mm_sub_epi32(_mm_max_epu32(before, after), after);
        _mm_storeu_si128((__m128i *)(g + j), gradient);
        max_g = _mm_max_epu32(max_g, gradient);
        if (j == K - 5) break;
    }
    max_g = _mm_max_epu32(max_g, _mm_shuffle_epi32(max_g, _MM_SHUFFLE(1, 0, 3, 2)));
    max_g = _mm_max_epu32(max_g, _mm_shuffle_epi32(max_g, _MM_SHUFFLE(2, 3, 0, 1)));
    return (uint32_t)_mm_cvtsi128_si32(max_g);
}
#endif

static NAPA_FORCE_INLINE int fit_sides_impl(const image_view *im, const vec2 in[4], vec2 out[4], double r_out, double r_in, int min_edge,
                     int outermost, int max_points, double *edge_width, edge_levels *levels, double cells,
                     vec2 alternate[4], vec2 curved[4], vec2 est_lens[4], int *est_ok, double *width_ratio,
                     int *frame_sides, vec2 centred[4], int clipped_seed) {
    const uint8_t *img = im->p;
    const int w = im->w, h = im->h, stride = im->stride;
    double width_sum = 0;
    int width_n = 0;
    double reach = 0.5 * (r_out + r_in);
    enum { MAXP = NAPA_SIDE_SAMPLES, KMAX = REFINEMENT_PROFILE_POINTS };
    /* The first (outermost) pass only has to land within a fraction of a cell for the early
     * decode, so it uses a shorter profile. */
    const int K = outermost ? INITIAL_PROFILE_POINTS : KMAX;
    vec2 cen = {0, 0};
    for (int k = 0; k < 4; k++) {
        cen.x += in[k].x * 0.25;
        cen.y += in[k].y * 0.25;
    }
    double lx[4], ly[4], dx[4], dy[4];
    double slx[4], sly[4], sdx[4], sdy[4];
    const int coarse = outermost == 2;
    /* With coarse native sampling, the threshold outline can move a side
     * onto a neighbouring edge. Keep both line estimates from these same
     * profiles until the complete quadrilaterals can be compared. */
    double alx[4], aly[4], adx[4], ady[4];
    double clx[4], cly[4], cdx[4], cdy[4];
    int any_alternate = 0, any_crossed = 0;
    curve_side curves[4];
    /* Through a known lens the sides are fitted where they are straight: in the plane facing the tag (lens_frame). */
    lens_frame lens_view;
    vec2 plane[4], plane_out[4];
    const int use_lens = im->lens != NULL && !outermost && lens_frame_init(im->lens, in, &lens_view, plane,
                                                        max_points > 24 ? NAPA_LENS_STRAIGHT_PX : NAPA_LENS_STRAIGHT_COARSE_PX);
    side_samples samples, crossing_samples;
    /* A normal window stays in the frame when every input corner clears its reach. */
    int partial_possible = 0, needs_partial = 0, track_lens = 0;
    const double profile_reach = fmax(r_out, r_in);
    for (int k = 0; k < 4; k++)
        partial_possible |= in[k].x < profile_reach || in[k].y < profile_reach ||
            in[k].x > w - 1 - profile_reach || in[k].y > h - 1 - profile_reach;
    /* Both the straight and curved fits bound each corner's movement from in by 4*reach+2.
     * A corner farther inside cannot trigger the shared-lens fit, which only runs at the frame. */
    if (est_lens != NULL && !use_lens) {
        double pad = 4 * reach + 4;
        for (int k = 0; k < 4; k++)
            track_lens |= !(in[k].x >= pad && in[k].y >= pad && in[k].x <= w - 1 - pad && in[k].y <= h - 1 - pad);
        *est_ok = 0;
    }
    edge_levels partial_levels = {.black = 255, .white = 0};
    const family_layout *partial_family = track_lens && levels != NULL &&
        (levels->model_pending || levels->has_model) ? levels->model_family : NULL;
    int partial_levels_ready = 0;
#if defined(NAPA_SSSE3_DISPATCH) && !defined(_MSC_VER) && defined(__x86_64__)
    const int use_sse41 = __builtin_cpu_supports("sse4.1") != 0;
#endif
    double side_width[4] = {0, 0, 0, 0};
    int side_widths[4] = {0, 0, 0, 0};
    for (int k = 0; k < 4; k++) {
        vec2 a = in[k], b = in[(k + 1) & 3];
        double ex = b.x - a.x, ey = b.y - a.y;
        double len = sqrt(ex * ex + ey * ey);
        if (len < 6.0) return 0;
        ex /= len;
        ey /= len;
        double nx = -ey, ny = ex;
        if ((cen.x - a.x) * nx + (cen.y - a.y) * ny < 0) {
            nx = -nx;
            ny = -ny;
        }
        /* The side's own frame for the samples (fit_*): the pixels, or through a lens the plane. Three normals
         * follow: nx, ny the side's in pixels; pnx, pny each profile's in pixels (through a lens, square to the
         * side where the lens draws it); fit_nx, fit_ny the side's in the fit frame. */
        vec2 fit_a = a;
        double fit_ex = ex, fit_ey = ey, fit_nx = nx, fit_ny = ny;
        lens_side lside;
        lens_profile_set lprof;
        if (use_lens) {
            if (!lens_side_init(&lens_view, plane[k], plane[(k + 1) & 3], len, nx, ny, &lside)) return 0;
            fit_a = plane[k], fit_ex = lside.sx, fit_ey = lside.sy, fit_nx = -fit_ey, fit_ny = fit_ex;
        }
        /* Dense passes (max_points > 24) take a profile every 1.5 px, averaging down sensor noise. */
        int np = (int)(len / (max_points > 24 ? 1.5 : 4.0));
        if (np < 6) np = 6;
        if (np > max_points) np = max_points;
        if (np > MAXP) np = MAXP;
        double px[MAXP], py[MAXP], wt[MAXP];
        double apx[MAXP], apy[MAXP], awt[MAXP];
        double cpx[MAXP], cpy[MAXP];
        int side_changed = 0, side_crossed = 0;
        int good = 0;
        double side_width_sum = width_sum;
        int side_width_n = width_n;
        double step = (r_out + r_in) / (K - 1);
        double margin = NAPA_SIDE_MARGIN;
        if (max_points > 24) {
            margin = NAPA_SIDE_MARGIN_WINDOWS * (r_out + r_in) / len;
            if (margin < NAPA_SIDE_MARGIN_PIXELS / len) margin = NAPA_SIDE_MARGIN_PIXELS / len;
            if (margin < NAPA_SIDE_MIN_MARGIN) margin = NAPA_SIDE_MIN_MARGIN;
            if (margin > NAPA_SIDE_MARGIN) margin = NAPA_SIDE_MARGIN;
        }
        double dt = (1 - 2 * margin) / np, min_g = min_edge * 0.5 * step * 16777216.0; /* best / (2 step) >= min_edge / 4 */
        /* Border runs end at the outer pixel face. Redistribute only if the segment extends past that face. */
        if (partial_possible && (clipped_seed || (levels && levels->weak_small_border)) && !im->lens &&
            (a.x < -.5 || b.x < -.5 || a.y < -.5 || b.y < -.5 ||
             a.x > w - .5 || b.x > w - .5 || a.y > h - .5 || b.y > h - .5))
            space_visible_profiles(im, a, b, nx, ny, r_out, r_in, len, outermost, np, &margin, &dt);
        const double cell_len = len / cells, cross_limit = NAPA_CROSSING_CELLS * len / cells, half_cell = len / (2.0 * cells);
        /* The profile step in 16.16 fixed point, rounded to nearest. */
        if (!(step > 0.0 && step < 16384.0)) return 0;
        double ixd = nx * step * 65536.0, iyd = ny * step * 65536.0;
        int32_t ixp = (int32_t)(ixd < 0 ? ixd - 0.5 : ixd + 0.5), iyp = (int32_t)(iyd < 0 ? iyd - 0.5 : iyd + 0.5);
        /* With a pixel to spare at both ends, rounding the fixed-point profile step
         * (at most K/2 units of 16.16) cannot leave the bilinear sampling domain. */
        const double guard = profile_reach + 2;
        const int interior = !use_lens && a.x >= guard && b.x >= guard && a.y >= guard && b.y >= guard &&
                             a.x <= w - guard && b.x <= w - guard && a.y <= h - guard && b.y <= h - guard;
        unsigned char zone[MAXP]; /* 0: the middle of the side; 1, 2: the ends the coarse passes leave out */
        int tried[3] = {0, 0, 0}, got[3] = {0, 0, 0}, retaken = 0;
        const double kept_width_sum = width_sum, kept_side_width = side_width[k];
        const int kept_width_n = width_n, kept_side_widths = side_widths[k];
        /* Adjacent samples of a straight, uniform edge can have identical fixed-point
         * profiles. Only the lobe calculation depends exclusively on those samples. */
        uint32_t profiles[2][(KMAX + 3) & ~3];
        int previous = 0, cached_left = 0, cached_right = 0;
        uint32_t cached_peak = 0;
        double cached_center = 0;
retake:
        side_crossed = 0;
        if (use_lens) lens_profiles(&lside, fit_a, plane[(k + 1) & 3], margin, dt, np, step, &lprof);
        for (int i = 0; i < np && good + (np - i) >= 3; i++) { /* stop once 3 edge points are out of reach */
            double t = margin + dt * (i + 0.5);
            const int z = t < NAPA_SIDE_MARGIN ? 1 : t > 1 - NAPA_SIDE_MARGIN ? 2 : 0;
            tried[z]++;
            double bx, by, pnx = nx, pny = ny, back_x = 0, back_y = 0;
            int32_t pixp = ixp, piyp = iyp;
            vec2 q = {0, 0};
            if (use_lens) {
                /* The profile crosses the side where the lens draws it, square to it there. */
                if (!lprof.ok[i]) continue;
                q = lprof.q[i], bx = lprof.b[i].x, by = lprof.b[i].y, pnx = lprof.n[i].x, pny = lprof.n[i].y;
                back_x = lprof.back[i].x, back_y = lprof.back[i].y, pixp = lprof.ix[i], piyp = lprof.iy[i];
            } else {
                bx = a.x + (b.x - a.x) * t, by = a.y + (b.y - a.y) * t;
            }
            uint32_t *prof = profiles[previous ^ 1]; /* grey levels in 8.24 fixed point */
            double sx0 = bx - pnx * r_out, sy0 = by - pny * r_out;
            /* Whole profile inside the image: skip per-sample clamping, and step in 16.16 fixed point
             * with 12-bit interpolation weights (1/8192 px); the profile and its gradient stay in fixed
             * point, with no conversion per sample. The fixed-point
             * walk is checked end to end, since its rounded step can drift past a profile that ends
             * right at the border (the floating-point test comes first and also rejects NaN). */
            int32_t fxp = 0, fyp = 0;
            int complete = interior, inside = interior;
            if (interior) {
                fxp = (int32_t)(sx0 * 65536.0); fyp = (int32_t)(sy0 * 65536.0);
            } else {
                double sx1 = bx + pnx * r_in, sy1 = by + pny * r_in;
                complete = sx0 >= 0 && sy0 >= 0 && sx1 >= 0 && sy1 >= 0 && sx0 <= w - 1 && sx1 <= w - 1 &&
                           sy0 <= h - 1 && sy1 <= h - 1;
                inside = complete && sx0 < w - 1 && sx1 < w - 1 && sy0 < h - 1 && sy1 < h - 1;
                if (inside) {
                    fxp = (int32_t)(sx0 * 65536.0); fyp = (int32_t)(sy0 * 65536.0);
                    int64_t endx = fxp + (int64_t)(K - 1) * pixp, endy = fyp + (int64_t)(K - 1) * piyp;
                    inside = endx >= 0 && endy >= 0 && endx < ((int64_t)(w - 1) << 16) && endy < ((int64_t)(h - 1) << 16);
                }
            }
            if (inside) {
#if defined(NAPA_SSSE3_DISPATCH) && !defined(_MSC_VER) && defined(__x86_64__)
                if (use_sse41) profile_fixed_sse41(img, stride, fxp, fyp, pixp, piyp, K, prof);
                else
#endif
                profile_fixed_at_edge(img, stride, fxp, fyp, pixp, piyp, K, prof);
                if (im->invert)
                    for (int j = 0; j < K; j++) prof[j] = (255u << 24) - prof[j];
            } else {
                for (int j = 0; j < K; j++) {
                    double o = -r_out + j * step;
                    prof[j] = (uint32_t)(sample_bilinear(im, bx + pnx * o, by + pny * o) * 16777216.0 + 0.5);
                }
            }
            /* outside (white) minus inside (black): the outer border edge is a positive peak. */
            int jl, jr;
            double cj;
            uint32_t best;
            if (cached_peak && prof[K / 2] == profiles[previous][K / 2] &&
                memcmp(prof, profiles[previous], (size_t)K * sizeof *prof) == 0) {
                jl = cached_left, jr = cached_right, cj = cached_center, best = cached_peak;
            } else {
                /* Both kernels fill g[1..K-2]. Each peak selector returns an index in that
                 * interval (or rejects the profile), and the lobe expansion stays inside it. */
                uint32_t g[KMAX];
                best = 0;
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
                /* K is 11 or 15. Cover every positive central difference with a
                 * four-lane saturating subtract; the last vector overlaps the prior
                 * one so both of its pixel loads stay inside the actual profile. */
                uint32x4_t max_g = vdupq_n_u32(0);
                for (int j = 1; j <= K - 5; j += 4) {
                    uint32x4_t gradient = vqsubq_u32(vld1q_u32(prof + j - 1), vld1q_u32(prof + j + 1));
                    vst1q_u32(g + j, gradient);
                    max_g = vmaxq_u32(max_g, gradient);
                }
                uint32x4_t tail_g = vqsubq_u32(vld1q_u32(prof + K - 6), vld1q_u32(prof + K - 4));
                vst1q_u32(g + K - 5, tail_g);
                best = vmaxvq_u32(vmaxq_u32(max_g, tail_g));
#elif defined(NAPA_SSE2)
#if defined(NAPA_SSSE3_DISPATCH) && !defined(_MSC_VER) && defined(__x86_64__)
                if (use_sse41) best = profile_grad_sse41(prof, g, K);
                else
#endif
                {
                /* The NEON block's twin. Flip the sign bits for unsigned
                 * comparisons; a lane's difference is kept only when positive. */
                const __m128i sign = _mm_set1_epi32(INT32_MIN);
                __m128i max_g = sign;
                for (int j = 1;; j += 4) {
                    if (j > K - 5) j = K - 5;
                    const __m128i before = _mm_loadu_si128((const __m128i *)(prof + j - 1));
                    const __m128i after = _mm_loadu_si128((const __m128i *)(prof + j + 1));
                    const __m128i gradient = _mm_and_si128(
                        _mm_cmpgt_epi32(_mm_xor_si128(before, sign), _mm_xor_si128(after, sign)), _mm_sub_epi32(before, after));
                    _mm_storeu_si128((__m128i *)(g + j), gradient);
                    const __m128i flipped = _mm_xor_si128(gradient, sign);
                    max_g = sse2_select(_mm_cmpgt_epi32(flipped, max_g), flipped, max_g);
                    if (j == K - 5) break;
                }
                __m128i other = _mm_shuffle_epi32(max_g, _MM_SHUFFLE(1, 0, 3, 2));
                max_g = sse2_select(_mm_cmpgt_epi32(other, max_g), other, max_g);
                other = _mm_shuffle_epi32(max_g, _MM_SHUFFLE(2, 3, 0, 1));
                max_g = sse2_select(_mm_cmpgt_epi32(other, max_g), other, max_g);
                best = (uint32_t)_mm_cvtsi128_si32(max_g) ^ UINT32_C(0x80000000);
                }
#elif defined(NAPA_NO_SIMD) && (defined(__x86_64__) || defined(_M_X64))
                if (K == INITIAL_PROFILE_POINTS) {
                    for (int j = 1; j < INITIAL_PROFILE_POINTS - 1; j++) {
                        const uint32_t d = prof[j - 1] > prof[j + 1] ? prof[j - 1] - prof[j + 1] : 0;
                        g[j] = d;
                        if (d > best) best = d;
                    }
                } else {
                    for (int j = 1; j < K - 1; j++) {
                        const uint32_t d = prof[j - 1] > prof[j + 1] ? prof[j - 1] - prof[j + 1] : 0;
                        g[j] = d;
                        if (d > best) best = d;
                    }
                }
#else
                for (int j = 1; j < K - 1; j++) {
                    g[j] = prof[j - 1] > prof[j + 1] ? prof[j - 1] - prof[j + 1] : 0;
                    if (g[j] > best) best = g[j];
                }
#endif
                if (best == 0 || (double)best < min_g) continue;
                int bj;
                if (outermost) {
                    bj = initial_plateau_peak(prof, K, min_g);
                    if (bj < 0 || (double)g[bj] < min_g) continue;
                    best = g[bj];
                } else {
                    for (bj = 1; bj < K - 2 && g[bj] != best; bj++) {}
                }
                /* Centre of mass of the positive gradient lobe around the peak. For an area-sampled edge
                 * this is the edge for an isolated symmetric ramp; trimming or squaring the weights biases
                 * sharp edges. The lobe ends where the gradient changes sign, and the final window is
                 * capped below half a cell, so the next payload edge never contributes. */
                jl = jr = bj;
                uint32_t floor_weight = best / 20;
#ifdef NAPA_SSE2
                {
                    /* Bit j: g[j] > floor_weight, for 1 <= j <= K - 2. The lobe is the run of
                     * set bits either side of bj; bit 0 stays clear and stops the left walk. */
                    const __m128i sign = _mm_set1_epi32(INT32_MIN);
                    const __m128i floor_flipped = _mm_set1_epi32((int32_t)(floor_weight ^ UINT32_C(0x80000000)));
                    unsigned above = 0;
                    for (int j = 1;; j += 4) {
                        if (j > K - 5) j = K - 5;
                        const __m128i v = _mm_xor_si128(_mm_loadu_si128((const __m128i *)(g + j)), sign);
                        above |= (unsigned)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(v, floor_flipped))) << j;
                        if (j == K - 5) break;
                    }
                    jr = bj + napa_ctz64(~(uint64_t)(above >> (bj + 1)));
                    jl = 64 - napa_clz64((~above & ((1u << bj) - 1)) | 1u);
                }
#else
                while (jl > 1 && g[jl - 1] > floor_weight) jl--;
                while (jr < K - 2 && g[jr + 1] > floor_weight) jr++;
#endif
                int64_t sg = 0, sj = 0;
                for (int j = jl; j <= jr; j++) {
                    sg += g[j];
                    sj += (int64_t)g[j] * j;
                }
                cj = sg > 0 ? (double)sj / (double)sg : bj;
                cached_left = jl, cached_right = jr, cached_center = cj, cached_peak = best;
                previous ^= 1;
            }
            const double mass_cj = cj;
            double acj = 0;
            int alternate_crossing = 0;
            /* When the edge ramp is wide against a cell (motion or defocus blur), the next edge's ramp
             * overlaps this one and biases the centre of mass. The crossing of the midpoint between
             * the tag's black and white reduces that bias when those local levels are measured accurately.
             * Black is scaled by the local white, so it follows lighting that varies across the tag. */
            if (levels != NULL && levels->black < levels->white &&
                (jr - jl + 1) * step > cross_limit) {
                /* Levels from the centres of the cells either side (white margin, black border), half
                 * a cell from the edge: outside the blurred ramp the window would sit in. */
                if (alternate != NULL) {
                    if (levels->model_pending) {
                        refresh_edge_light(im, in, levels, 0);
                        levels->model_pending = 0;
                    }
                    if (levels->has_model) {
                        double local_mid = levels->midpoint[0] +
                            levels->midpoint[1] * (bx - levels->cx) / levels->scale +
                            levels->midpoint[2] * (by - levels->cy) / levels->scale;
                        double mid = local_mid * 16777216.0;
                        double crossing = nearest_midpoint_crossing(prof, K, jl, jr, mid, cj);
                        if (crossing >= 0) acj = crossing, alternate_crossing = 1;
                        if (alternate_crossing && cell_len >= NAPA_BALANCE_MIN_CELL) acj = balanced_crossing(prof, K, step, acj, mid);
                    }
                }
                /* The midpoint between the plateau levels half a cell either side of the estimate.
                 * Up to three fixed-point iterations converge on blurred and oblique edges; small
                 * tags also keep the pre-crossing centre-of-mass sides in centred[] for single-pass
                 * decoding when half-cell probes pull into neighbouring payload cells. */
                double last_mid = 0;
                int crossed = 0;
                for (int iter = 0; iter < 3; iter++) {
                    double pos0 = -r_out + cj * step, level[2]; /* white outside, black inside */
                    const double level_x[2] = {bx + pnx * (pos0 - half_cell), bx + pnx * (pos0 + half_cell)};
                    const double level_y[2] = {by + pny * (pos0 - half_cell), by + pny * (pos0 + half_cell)};
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
                    vst1q_f64(level, sample_bilinear_pair(im, vld1q_f64(level_x), vld1q_f64(level_y)));
#else
                    sample_at(im, level_x, level_y, 2, level);
#endif
                    double mid = 0.5 * (level[0] + level[1]) * 16777216.0;
                    double best_c = nearest_midpoint_crossing(prof, K, jl, jr, mid, cj);
                    if (best_c < 0) break;
                    const double move = fabs(best_c - cj);
                    cj = best_c;
                    last_mid = mid;
                    crossed = 1;
                    if (move < 1e-3) break;
                }
                if (crossed && cell_len >= NAPA_BALANCE_MIN_CELL) cj = balanced_crossing(prof, K, step, cj, last_mid);
            }
            width_sum += (jr - jl + 1) * step;
            width_n++;
            side_width[k] += (jr - jl + 1) * step, side_widths[k]++;
            double pos = -r_out + cj * step;
            if (use_lens) px[good] = q.x + back_x * pos, py[good] = q.y + back_y * pos;
            else px[good] = bx + pnx * pos, py[good] = by + pny * pos;
            if (centred != NULL) {
                const double mass_pos = -r_out + mass_cj * step;
                if (use_lens) cpx[good] = q.x + back_x * mass_pos, cpy[good] = q.y + back_y * mass_pos;
                else cpx[good] = bx + pnx * mass_pos, cpy[good] = by + pny * mass_pos;
                side_crossed |= cj != mass_cj;
            }
            wt[good] = (double)best * (1.0 / (1 << 24));
            if (track_lens) {
                samples.x[k][good] = px[good], samples.y[k][good] = py[good];
                samples.w[k][good] = complete ? wt[good] : 0;
                crossing_samples.x[k][good] = px[good], crossing_samples.y[k][good] = py[good];
                crossing_samples.w[k][good] = 0;
                if (partial_possible && levels != NULL && levels->white > levels->black) {
                    if (!partial_levels_ready) {
                        if (partial_family != NULL) {
                            partial_levels = (edge_levels){.model_family = partial_family};
                            refresh_edge_light(im, in, &partial_levels, 1);
                        } else partial_levels.black = 255, partial_levels.white = 0;
                        partial_levels_ready = 1;
                    }
                    if (partial_levels.white - partial_levels.black >= min_edge) {
                        const double mid = partial_levels.has_model ? partial_levels.midpoint[0] +
                            partial_levels.midpoint[1] * (bx - partial_levels.cx) / partial_levels.scale +
                            partial_levels.midpoint[2] * (by - partial_levels.cy) / partial_levels.scale :
                            0.5 * (partial_levels.white + partial_levels.black);
                        double offset, weight;
                        if (observed_profile_edge(im, prof, K, (vec2){bx, by}, (vec2){pnx, pny},
                                                  r_out, step, mid, min_edge, &offset, &weight)) {
                            crossing_samples.x[k][good] = bx + pnx * offset, crossing_samples.y[k][good] = by + pny * offset;
                            crossing_samples.w[k][good] = weight;
                        }
                    }
                }
            }
            if (alternate != NULL && (alternate_crossing || side_changed)) {
                if (!side_changed) {
                    memcpy(apx, px, (size_t)good * sizeof(double));
                    memcpy(apy, py, (size_t)good * sizeof(double));
                    memcpy(awt, wt, (size_t)good * sizeof(double));
                }
                double apos = alternate_crossing ? -r_out + acj * step : pos;
                if (use_lens) apx[good] = q.x + back_x * apos, apy[good] = q.y + back_y * apos;
                else apx[good] = bx + pnx * apos, apy[good] = by + pny * apos;
                awt[good] = wt[good];
                side_changed |= alternate_crossing;
            }
            zone[good] = (unsigned char)z, got[z]++;
            good++;
        }
        if (good < 3) {
            width_sum = side_width_sum, width_n = side_width_n; /* this side's few edge points aren't its edge */
            /* Only a caller that tracks the mark (and so measures the side later) may use the frame edge. */
            /* A frame boundary is in pixels, not the lens fit's tangent plane. */
            if (use_lens || frame_sides == NULL) return 0;
            if (frame_side(im, a, b, r_out, &lx[k], &ly[k], &dx[k], &dy[k])) {
                *frame_sides |= 1 << k;
            } else {
                /* A projected vertex, or an outline spanning the entire frame,
                 * can leave fewer than three observations on a real ink edge.
                 * Keep its seed direction through a measured point if available.
                 * A component ending at just one frame corner can still restore
                 * its clipped extreme from the other contour points. */
                if (!outermost || !clipped_seed || (inside_frame(im, a) && inside_frame(im, b))) return 0;
                int projected = 0, left = 0, right = 0, top = 0, bottom = 0;
                for (int j = 0; j < 4; j++) {
                    projected |= !sample_is_observed(im, in[j].x, in[j].y);
                    left |= in[j].x <= 0; right |= in[j].x >= w - 1;
                    top |= in[j].y <= 0; bottom |= in[j].y >= h - 1;
                }
                if (!projected && !(left && right) && !(top && bottom)) return 0;
                lx[k] = good ? px[0] : a.x; ly[k] = good ? py[0] : a.y;
                dx[k] = ex; dy[k] = ey;
            }
            if (coarse) slx[k] = lx[k], sly[k] = ly[k], sdx[k] = dx[k], sdy[k] = dy[k];
            clx[k] = lx[k], cly[k] = ly[k], cdx[k] = dx[k], cdy[k] = dy[k];
            curves[k].qualified = 0, samples.n[k] = crossing_samples.n[k] = 0;
            side_width[k] = 0, side_widths[k] = 0;
            alx[k] = lx[k], aly[k] = ly[k], adx[k] = dx[k], ady[k] = dy[k];
            continue;
        }
        if (margin < NAPA_SIDE_MARGIN && !retaken && got[0] >= 4) {
            /* An end of the side joins the fit only where the border runs through it unbroken: every profile found an
             * edge, each about as strong as the middle of the side's and close to the line through the middle. Anything
             * lying across the border near a corner breaks one of the three, and the side is taken again as before. */
            double sw = 0, su = 0, sv = 0, suu = 0, suv = 0;
            for (int i = 0; i < good; i++) {
                if (zone[i]) continue;
                const double u = (px[i] - fit_a.x) * fit_ex + (py[i] - fit_a.y) * fit_ey, v = (px[i] - fit_a.x) * fit_nx + (py[i] - fit_a.y) * fit_ny;
                sw += wt[i], su += wt[i] * u, sv += wt[i] * v, suu += wt[i] * u * u, suv += wt[i] * u * v;
            }
            const double typical = sw / got[0], den = sw * suu - su * su;
            int broken = got[1] < tried[1] || got[2] < tried[2] || !(den > 0);
            if (!broken) {
                const double slope = (sw * suv - su * sv) / den, offset = (sv - slope * su) / sw;
                double reach_px = NAPA_SIDE_END_REACH_CELLS * len / cells;
                if (reach_px < 0.5) reach_px = 0.5;
                for (int i = 0; i < good && !broken; i++) {
                    if (!zone[i]) continue;
                    const double u = (px[i] - fit_a.x) * fit_ex + (py[i] - fit_a.y) * fit_ey, v = (px[i] - fit_a.x) * fit_nx + (py[i] - fit_a.y) * fit_ny;
                    broken = !(wt[i] >= NAPA_SIDE_END_MIN_STRENGTH * typical && wt[i] <= NAPA_SIDE_END_MAX_STRENGTH * typical) ||
                             fabs(v - offset - slope * u) > reach_px;
                }
            }
            if (broken) {
                retaken = 1, margin = NAPA_SIDE_MARGIN, dt = (1 - 2 * margin) / np, good = 0, side_changed = 0;
                tried[0] = tried[1] = tried[2] = got[0] = got[1] = got[2] = 0;
                width_sum = kept_width_sum, width_n = kept_width_n, side_width[k] = kept_side_width, side_widths[k] = kept_side_widths;
                goto retake;
            }
        }
        /* TLS compacts its arrays, so assess curvature from the original weighted samples first. */
        if (curved != NULL) fit_curve_side(&curves[k], fit_a, use_lens ? plane[(k + 1) & 3] : b, px, py, wt, good);
        if (track_lens) {
            samples.n[k] = crossing_samples.n[k] = good;
            /* Prefer complete gradients. If one side needs recovery, use crossings on all four sides:
             * mixing the two position estimators can make pixel-phase differences look like a lens. */
            int complete_points = 0;
            for (int i = 0; i < good; i++) complete_points += samples.w[k][i] > 0;
            needs_partial |= complete_points < NAPA_LENS_MIN_SIDE_POINTS;
        }
        if (centred != NULL && side_crossed) {
            double cwt[MAXP]; /* the line fit drops outliers in place */
            memcpy(cwt, wt, (size_t)good * sizeof(double));
            if (!fit_side_line(cpx, cpy, cwt, good, reach, &clx[k], &cly[k], &cdx[k], &cdy[k])) side_crossed = 0;
        }
        double wlo = 0, whi = 0, px0[INITIAL_SIDE_POINTS], py0[INITIAL_SIDE_POINTS], wt0[INITIAL_SIDE_POINTS];
        const int check_strong = outermost && good >= 4 && good <= INITIAL_SIDE_POINTS;
        if (check_strong || coarse) {
            wlo = whi = wt[0];
            for (int i = 0; i < good; i++) {
                px0[i] = px[i], py0[i] = py[i], wt0[i] = wt[i];
                if (wt[i] < wlo) wlo = wt[i];
                if (wt[i] > whi) whi = wt[i];
            }
        }
        if (!outermost && !use_lens && reach > cell_len && reach < 2 * cell_len &&
            levels && levels->all_border_dark && levels->supported_word) {
            if (!fit_unresolved_side(px, py, wt, good, reach, a, b, nx, ny, cell_len, &lx[k], &ly[k], &dx[k], &dy[k])) return 0;
        } else if (!fit_side_line(px, py, wt, good, reach, &lx[k], &ly[k], &dx[k], &dy[k]))
            return 0;
        /* Fit the same profiles with stronger weights when edge strengths differ substantially or
         * the profile windows overlap on a coarse level. In the latter case the stronger line
         * must have a majority of inliers and the displaced samples all to one side. */
        const int unequal_strength = good >= 5 && whi >= 2 * wlo;
        if (check_strong && (unequal_strength || (r_out > 2.5 && len <= (good - 1) * (r_out + r_in)))) {
            double l_smax = 0;
            int nstrong = 0;
            for (int i = 0; i < good; i++) {
                if (wt0[i] >= 0.3 * whi) {
                    const double d_ = fabs((px0[i] - lx[k]) * (-dy[k]) + (py0[i] - ly[k]) * dx[k]);
                    if (d_ > l_smax) l_smax = d_;
                    nstrong++;
                }
            }
            if (nstrong >= 3 && l_smax > 0.35) {
                double spx[INITIAL_SIDE_POINTS], spy[INITIAL_SIDE_POINTS], swt[INITIAL_SIDE_POINTS];
                for (int i = 0; i < good; i++) spx[i] = px0[i], spy[i] = py0[i], swt[i] = wt0[i] * wt0[i];
                double strong_lx, strong_ly, strong_dx, strong_dy;
                if (fit_side_line(spx, spy, swt, good, reach, &strong_lx, &strong_ly, &strong_dx, &strong_dy) &&
                    fabs(dx[k] * strong_dy - dy[k] * strong_dx) >= 0.08) {
                    int s_tight = 0, s_hi = 0, loses_inlier = 0, near_outlier = 0;
                    int outlier_sides = 0;
                    double s_sum = 0, l_sum = 0;
                    for (int i = 0; i < good; i++) {
                        if (wt0[i] >= 0.3 * whi) {
                            const double residual = (px0[i] - strong_lx) * (-strong_dy) + (py0[i] - strong_ly) * strong_dx;
                            const double sd_ = fabs(residual);
                            if (sd_ > 0.5) {
                                outlier_sides |= residual > 0 ? 1 : 2;
                                near_outlier |= sd_ <= 1.0 + 0.1 * reach;
                            }
                            const double ld_ = fabs((px0[i] - lx[k]) * (-dy[k]) + (py0[i] - ly[k]) * dx[k]);
                            /* At native resolution the threshold outline independently measures the
                             * side direction. Keep its corroborated line if squaring discards a strong inlier. */
                            if (r_out <= 2.5 && wt0[i] >= 0.5 * whi && ld_ <= 1.0 + 0.1 * reach && sd_ > 1.0 + 0.1 * reach &&
                                fabs(ex * dy[k] - ey * dx[k]) < fabs(ex * strong_dy - ey * strong_dx))
                                loses_inlier = 1;
                            if (sd_ <= 0.5) {
                                s_tight++;
                                if (wt0[i] >= 0.5 * whi) s_hi++;
                                s_sum += sd_, l_sum += ld_;
                            }
                        }
                    }
                    const int line_majority = s_tight * 2 > good && outlier_sides != 0 && outlier_sides != 3 && !near_outlier;
                    if (!loses_inlier && s_tight >= 3 && s_hi >= 2 && l_sum >= 2.0 * s_sum &&
                        (unequal_strength || line_majority)) {
                        /* A strong neighbouring edge can pull the fit beyond the
                         * profile window. Keep the native outline when it agrees
                         * with the ordinary line and most of the measured points. */
                        int linear_tight = 0;
                        if (r_out <= 2.5 && fabs(ex * dy[k] - ey * dx[k]) * len <= 1 &&
                            fabs(ex * strong_dy - ey * strong_dx) * len > r_out + r_in) {
                            for (int i = 0; i < good; i++)
                                linear_tight += fabs((px0[i] - lx[k]) * dy[k] - (py0[i] - ly[k]) * dx[k]) <= 0.5;
                        }
                        if (2 * linear_tight <= good)
                            lx[k] = strong_lx, ly[k] = strong_ly, dx[k] = strong_dx, dy[k] = strong_dy;
                    }
                }
            }
        }
        if (coarse) {
            int separated = 0;
            if (r_out + r_in > 0.5 * len && r_out > 3 && good >= 5) {
                for (int i = 0; i < good; i++)
                    separated |= fabs((px0[i] - lx[k]) * dy[k] - (py0[i] - ly[k]) * dx[k]) > 0.5;
            }
            if (!separated ||
                !fit_profile_majority(px0, py0, wt0, good, reach, &slx[k], &sly[k], &sdx[k], &sdy[k])) {
                for (int i = 0; i < good; i++) wt0[i] *= wt0[i];
                if (!fit_side_line(px0, py0, wt0, good, reach, &slx[k], &sly[k], &sdx[k], &sdy[k])) {
                    slx[k] = lx[k], sly[k] = ly[k], sdx[k] = dx[k], sdy[k] = dy[k];
                }
            }
        }
        if (centred != NULL && !side_crossed) clx[k] = lx[k], cly[k] = ly[k], cdx[k] = dx[k], cdy[k] = dy[k];
        any_crossed |= side_crossed;
        if (alternate != NULL) {
            any_alternate |= side_changed;
            if (!side_changed || !fit_side_line_soft(apx, apy, awt, good, reach, &alx[k], &aly[k], &adx[k], &ady[k])) {
                alx[k] = lx[k]; aly[k] = ly[k]; adx[k] = dx[k]; ady[k] = dy[k];
            }
        }
    }
    *edge_width = width_n ? width_sum / width_n : 0;
    for (int k = 0; k < 4; k++) {
        int p = (k + 3) & 3; /* corner k joins side k-1 and side k */
        double cross = dx[p] * dy[k] - dy[p] * dx[k];
        if (fabs(cross) < 0.2) return 0;
        double ddx = lx[k] - lx[p], ddy = ly[k] - ly[p];
        double t = (ddx * dy[k] - ddy * dx[k]) / cross;
        out[k].x = lx[p] + t * dx[p];
        out[k].y = ly[p] + t * dy[p];
        if (use_lens) {
            plane_out[k] = out[k];
            if (!lens_from_plane(&lens_view, out[k].x, out[k].y, &out[k])) return 0;
        }
        double mv = fabs(out[k].x - in[k].x) + fabs(out[k].y - in[k].y);
        if (mv > 4.0 * reach + 2.0) {
            /* At a clipped edge the last pixel centre stands in for the
             * boundary halfway to the next pixel. Include that half-pixel
             * allowance only along a cut axis on the initial fit. */
            if (outermost && clipped_seed) {
                if ((in[k].x == 0 && out[k].x < 0) || (in[k].x == w - 1 && out[k].x > w - 1))
                    mv -= fmin(0.5, fabs(out[k].x - in[k].x));
                if ((in[k].y == 0 && out[k].y < 0) || (in[k].y == h - 1 && out[k].y > h - 1))
                    mv -= fmin(0.5, fabs(out[k].y - in[k].y));
                if (mv <= 4.0 * reach + 2.0) continue;
            }
            if (!outermost || !clipped_seed || sample_is_observed(im, in[k].x, in[k].y)) return 0;
            /* Extrapolating a short visible span can move the intersection far
             * outside the sensor. Keep the proposed vertex for the initial read. */
            out[k] = in[k];
        }
    }
    if (coarse) {
        vec2 strong[4];
        double shift = 0;
        int complete = 1;
        for (int k = 0; k < 4; k++) {
            int j = (k + 3) & 3;
            double cross = sdx[j] * sdy[k] - sdy[j] * sdx[k];
            if (fabs(cross) < 0.2) {
                complete = 0;
                break;
            }
            double t = ((slx[k] - slx[j]) * sdy[k] - (sly[k] - sly[j]) * sdx[k]) / cross;
            strong[k] = (vec2){slx[j] + t * sdx[j], sly[j] + t * sdy[j]};
            if (fabs(strong[k].x - in[k].x) + fabs(strong[k].y - in[k].y) > 4 * reach + 2) {
                complete = 0;
                break;
            }
            shift = fmax(shift, fmax(fabs(strong[k].x - out[k].x), fabs(strong[k].y - out[k].y)));
        }
        if (complete && shift > 0.5 && prefer_coarse_grid(im, out, strong, min_edge))
            memcpy(out, strong, sizeof strong);
    }
    if (use_lens) lens_memo_chain(&lens_view, in, out, plane_out);
    if (centred != NULL) {
        int valid = any_crossed && !use_lens;
        for (int k = 0; k < 4 && valid; k++) {
            int p = (k + 3) & 3;
            double cross = cdx[p] * cdy[k] - cdy[p] * cdx[k];
            if (!(fabs(cross) >= 0.2)) { valid = 0; break; }
            double ddx = clx[k] - clx[p], ddy = cly[k] - cly[p];
            double t = (ddx * cdy[k] - ddy * cdx[k]) / cross;
            centred[k].x = clx[p] + t * cdx[p];
            centred[k].y = cly[p] + t * cdy[p];
            double mv = fabs(centred[k].x - in[k].x) + fabs(centred[k].y - in[k].y);
            if (!(mv <= 4.0 * reach + 2.0)) valid = 0;
        }
        if (!valid) memcpy(centred, out, 4 * sizeof(vec2));
    }
    if (alternate != NULL && !any_alternate) memcpy(alternate, out, 4 * sizeof(vec2));
    if (alternate != NULL && any_alternate) {
        int valid = 1;
        for (int k = 0; k < 4; k++) {
            int p = (k + 3) & 3;
            double cross = adx[p] * ady[k] - ady[p] * adx[k];
            if (fabs(cross) < 0.2) { valid = 0; break; }
            double ddx = alx[k] - alx[p], ddy = aly[k] - aly[p];
            double t = (ddx * ady[k] - ddy * adx[k]) / cross;
            alternate[k].x = alx[p] + t * adx[p];
            alternate[k].y = aly[p] + t * ady[p];
            if (use_lens && !lens_from_plane(&lens_view, alternate[k].x, alternate[k].y, &alternate[k])) { valid = 0; break; }
            double mv = fabs(alternate[k].x - in[k].x) + fabs(alternate[k].y - in[k].y);
            if (!(mv <= 4.0 * reach + 2.0)) { valid = 0; break; }
        }
        if (!valid) memcpy(alternate, out, 4 * sizeof(vec2));
    }
    if (curved != NULL) {
        vec2 proposal[4];
        memcpy(curved, out, 4 * sizeof(vec2));
        if (!use_lens) {
            if (intersect_curves(curves, in, out, lx, ly, dx, dy, reach, proposal)) memcpy(curved, proposal, sizeof proposal);
        } else if (intersect_curves(curves, plane, plane_out, lx, ly, dx, dy, reach, proposal)) {
            /* What bow is left in the plane is the tag's own (a bent sheet), not the lens. */
            int mapped = 1;
            for (int k = 0; k < 4 && mapped; k++) mapped = lens_from_plane(&lens_view, proposal[k].x, proposal[k].y, &proposal[k]);
            if (mapped) memcpy(curved, proposal, sizeof proposal);
        }
    }
    if (width_ratio != NULL) {
        double narrow = HUGE_VAL, wide = 0;
        for (int k = 0; k < 4; k++) {
            const double mean = side_widths[k] ? side_width[k] / side_widths[k] : 0;
            if (mean < narrow) narrow = mean;
            if (mean > wide) wide = mean;
        }
        width_ratio[0] = narrow > 0 ? wide / narrow : 1;
        width_ratio[1] = wide;
    }
    if (est_lens != NULL && use_lens) *est_ok = 0; /* the lens is already known */
    else if (track_lens) {
        int near_frame = 0, corner_clear[4], side_clear[4];
        for (int k = 0; k < 4; k++) {
            corner_clear[k] = inside_frame(im, out[k]) && inside_frame(im, curved[k]);
            near_frame |= !corner_clear[k];
        }
        for (int k = 0; k < 4; k++) side_clear[k] = corner_clear[k] && corner_clear[(k + 1) & 3];
        *est_ok = near_frame && shared_lens_quad(im, needs_partial ? &crossing_samples : &samples, side_clear, in, reach, est_lens);
    }
    return 1;
}

static int fit_sides(const image_view *im, const vec2 in[4], vec2 out[4], double r_out, double r_in, int min_edge,
                     int outermost, int max_points, double *edge_width, edge_levels *levels, double cells, int *frame_sides) {
    return fit_sides_impl(im, in, out, r_out, r_in, min_edge, outermost, max_points, edge_width, levels, cells,
                          NULL, NULL, NULL, NULL, NULL, frame_sides, NULL, 0);
}

static int fit_initial_sides(const image_view *im, const vec2 in[4], vec2 out[4],
                             double r_out, double r_in, int min_edge, double *width,
                             double cells, int *frame_sides, int coarse, int clipped_seed) {
    /* A short later side will fail the same fit after sampling earlier sides.
     * Check those lengths before spending profiles; side zero is checked first
     * by the fitter itself. Failed initial-fit outputs are never consumed. */
    for (int k = 1; k < 4; k++) {
        double x = in[(k + 1) & 3].x - in[k].x, y = in[(k + 1) & 3].y - in[k].y;
        if (x * x + y * y < 36.0) return 0;
    }
    if (coarse)
        return fit_sides_impl(im, in, out, r_out, r_in, min_edge, 2, INITIAL_SIDE_POINTS, width, NULL,
                              cells, NULL, NULL, NULL, NULL, NULL, frame_sides, NULL, clipped_seed);
    return fit_sides_impl(im, in, out, r_out, r_in, min_edge, 1, INITIAL_SIDE_POINTS, width, NULL,
                          cells, NULL, NULL, NULL, NULL, NULL, frame_sides, NULL, clipped_seed);
}

/* fit_sides with the alternatives the final fit weighs. est_lens / est_ok: near the frame and without a calibrated
 * lens, the corners a radial lens estimated from the tag's own bowed sides would give (shared_lens_quad), and whether
 * one was found. Ordinary tags keep centred compile-time NULL so its stack arrays stay off the hot pass; small and
 * undersized tags call fit_sides_alternate_centred to also capture each profile's pre-crossing centre-of-mass sides. */
static int fit_sides_alternate(const image_view *im, const vec2 in[4], vec2 out[4], double r_out, double r_in, int min_edge,
                     int outermost, int max_points, double *edge_width, edge_levels *levels, double cells, vec2 alternate[4], vec2 curved[4], vec2 est_lens[4], int *est_ok, double *width_ratio, int *frame_sides) {
    return fit_sides_impl(im, in, out, r_out, r_in, min_edge, outermost, max_points, edge_width, levels, cells,
                          alternate, curved, est_lens, est_ok, width_ratio, frame_sides, NULL, 0);
}

static NAPA_NOINLINE int fit_sides_alternate_centred(const image_view *im, const vec2 in[4], vec2 out[4], double r_out, double r_in, int min_edge,
                     int outermost, int max_points, double *edge_width, edge_levels *levels, double cells, vec2 alternate[4], vec2 curved[4], vec2 est_lens[4], int *est_ok, double *width_ratio, int *frame_sides, vec2 centred[4]) {
    return fit_sides_impl(im, in, out, r_out, r_in, min_edge, outermost, max_points, edge_width, levels, cells,
                          alternate, curved, est_lens, est_ok, width_ratio, frame_sides, centred, 0);
}

/* The shared-white model denoises geometry after a tag already decodes.
 * When ordinary final decoding fails, retain recovery from independent light
 * planes. This cold refit uses the same input quad, image, samples and window;
 * it does not rerun proposals or add a frame pass. */
static NAPA_NOINLINE int fit_independent_alternate(const image_view *im, const vec2 in[4], vec2 alternate[4],
                         double reach, int min_edge, double cells, const edge_levels *levels) {
    edge_levels independent = *levels;
    memcpy(independent.midpoint, levels->independent_midpoint, sizeof independent.midpoint);
    independent.model_pending = 0;
    vec2 ordinary[4];
    double width = 0;
    return fit_sides_alternate(im, in, ordinary, reach, reach, min_edge, 0, NAPA_FINAL_POINTS,
                              &width, &independent, cells, alternate, NULL, NULL, NULL, NULL, NULL);
}

static double signed_area(const vec2 q[4]) {
    double s = 0;
    for (int k = 0; k < 4; k++) {
        s += q[k].x * q[(k + 1) & 3].y - q[k].y * q[(k + 1) & 3].x;
    }
    return 0.5 * s;
}

/* Projective map of the unit square (0..1) onto quad q (Heckbert). */
static void square_to_quad(const vec2 q[4], double H[9]) {
    double x0 = q[0].x, y0 = q[0].y, x1 = q[1].x, y1 = q[1].y;
    double x2 = q[2].x, y2 = q[2].y, x3 = q[3].x, y3 = q[3].y;
    double sx = x0 - x1 + x2 - x3, sy = y0 - y1 + y2 - y3;
    double dx1 = x1 - x2, dx2 = x3 - x2, dy1 = y1 - y2, dy2 = y3 - y2;
    double g = 0, hh = 0;
    double den = dx1 * dy2 - dx2 * dy1;
    if (fabs(den) > 1e-12 && (fabs(sx) > 1e-12 || fabs(sy) > 1e-12)) {
        g = (sx * dy2 - dx2 * sy) / den;
        hh = (dx1 * sy - sx * dy1) / den;
    }
    H[0] = x1 - x0 + g * x1;
    H[1] = x3 - x0 + hh * x3;
    H[2] = x0;
    H[3] = y1 - y0 + g * y1;
    H[4] = y3 - y0 + hh * y3;
    H[5] = y0;
    H[6] = g;
    H[7] = hh;
    H[8] = 1;
}

static inline vec2 project(const double H[9], double u, double v) {
    double iz = 1.0 / (H[6] * u + H[7] * v + H[8]);
    vec2 p = {(H[0] * u + H[1] * v + H[2]) * iz, (H[3] * u + H[4] * v + H[5]) * iz};
    return p;
}

static inline int project_checked(const double H[9], double u, double v, vec2 *out) {
    double z = H[6] * u + H[7] * v + H[8];
    if (!(z > 1e-3)) return 0;
    double iz = 1.0 / z;
    double x = (H[0] * u + H[1] * v + H[2]) * iz;
    double y = (H[3] * u + H[4] * v + H[5]) * iz;
    if (!isfinite(x) || !isfinite(y)) return 0;
    out->x = x, out->y = y;
    return 1;
}

/* Project/sample two points with the scalar operation order and NaN-safe clamps.
 * All families, including inverted families, retain the same floating-point values. */
static void sample_points_impl(const image_view *im, const double H[9], const double *u, const double *v, int n,
                               double *out, vec2 *rawcoords) {
    int i = 0;
#ifdef NAPA_SSE2
    const __m128d h0 = _mm_set1_pd(H[0]), h1 = _mm_set1_pd(H[1]), h2 = _mm_set1_pd(H[2]), h3 = _mm_set1_pd(H[3]);
    const __m128d h4 = _mm_set1_pd(H[4]), h5 = _mm_set1_pd(H[5]), h6 = _mm_set1_pd(H[6]), h7 = _mm_set1_pd(H[7]);
    const __m128d h8 = _mm_set1_pd(H[8]), one = _mm_set1_pd(1.0);
    const int stride = im->stride, invert = im->invert;
    enum { SSE2_BATCH_PAIRS = 16 };
    while (n - i >= 2) {
        sse2_bilinear_pair samples[SSE2_BATCH_PAIRS];
        int pairs = (n - i) / 2;
        if (pairs > SSE2_BATCH_PAIRS) pairs = SSE2_BATCH_PAIRS;
        for (int j = 0; j < pairs; j++) {
            const int k = i + 2 * j;
            __m128d U = _mm_loadu_pd(u + k), V = _mm_loadu_pd(v + k);
            __m128d iz = _mm_div_pd(one, _mm_add_pd(_mm_add_pd(_mm_mul_pd(h6, U), _mm_mul_pd(h7, V)), h8));
            __m128d x = _mm_mul_pd(_mm_add_pd(_mm_add_pd(_mm_mul_pd(h0, U), _mm_mul_pd(h1, V)), h2), iz);
            __m128d y = _mm_mul_pd(_mm_add_pd(_mm_add_pd(_mm_mul_pd(h3, U), _mm_mul_pd(h4, V)), h5), iz);
            if (rawcoords) {
                rawcoords[k].x = _mm_cvtsd_f64(x);
                rawcoords[k].y = _mm_cvtsd_f64(y);
                rawcoords[k + 1].x = _mm_cvtsd_f64(_mm_unpackhi_pd(x, x));
                rawcoords[k + 1].y = _mm_cvtsd_f64(_mm_unpackhi_pd(y, y));
            }
            samples[j] = prepare_bilinear_pair_sse2(im, x, y);
        }
        if (!invert) {
            for (int j = 0; j < pairs; j++)
                _mm_storeu_pd(out + i + 2 * j, read_bilinear_pair_sse2(stride, samples[j]));
        } else {
            const __m128d c255 = _mm_set1_pd(255.0);
            for (int j = 0; j < pairs; j++)
                _mm_storeu_pd(out + i + 2 * j, _mm_sub_pd(c255, read_bilinear_pair_sse2(stride, samples[j])));
        }
        i += 2 * pairs;
    }
#elif defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
    const float64x2_t h0 = vdupq_n_f64(H[0]), h1 = vdupq_n_f64(H[1]), h2 = vdupq_n_f64(H[2]), h3 = vdupq_n_f64(H[3]);
    const float64x2_t h4 = vdupq_n_f64(H[4]), h5 = vdupq_n_f64(H[5]), h6 = vdupq_n_f64(H[6]), h7 = vdupq_n_f64(H[7]);
    const float64x2_t h8 = vdupq_n_f64(H[8]), one = vdupq_n_f64(1.0);
    /* A border profile projects 32 points after checking its payload sample.
     * Stage their addresses together on the Pi, then issue the pixel gathers. */
#ifdef NAPA_LINUX_AARCH64
    enum { BATCH_PAIRS = 16 };
#else
    enum { BATCH_PAIRS = 1 };
#endif
    while (n - i >= 2) {
        bilinear_pair samples[BATCH_PAIRS];
        int pairs = (n - i) / 2;
        if (pairs > BATCH_PAIRS) pairs = BATCH_PAIRS;
        for (int j = 0; j < pairs; j++) {
            int k = i + 2 * j;
            const float64x2_t U = vld1q_f64(u + k), V = vld1q_f64(v + k);
            const float64x2_t iz = vdivq_f64(one, vaddq_f64(vaddq_f64(vmulq_f64(h6, U), vmulq_f64(h7, V)), h8));
            const float64x2_t x = vmulq_f64(vaddq_f64(vaddq_f64(vmulq_f64(h0, U), vmulq_f64(h1, V)), h2), iz);
            const float64x2_t y = vmulq_f64(vaddq_f64(vaddq_f64(vmulq_f64(h3, U), vmulq_f64(h4, V)), h5), iz);
            if (rawcoords) {
                rawcoords[k].x = vgetq_lane_f64(x, 0);
                rawcoords[k].y = vgetq_lane_f64(y, 0);
                rawcoords[k + 1].x = vgetq_lane_f64(x, 1);
                rawcoords[k + 1].y = vgetq_lane_f64(y, 1);
            }
            samples[j] = prepare_bilinear_pair(im, x, y);
        }
        for (int j = 0; j < pairs; j++)
            vst1q_f64(out + i + 2 * j, read_bilinear_pair(im, samples[j]));
        i += 2 * pairs;
    }
#elif defined(NAPA_NO_SIMD) && (defined(__x86_64__) || defined(_M_X64))
    const uint8_t *img = im->p;
    const int stride = im->stride, invert = im->invert;
    const double xmax = im->w - 1.001, ymax = im->h - 1.001;
    const double h0 = H[0], h1 = H[1], h2 = H[2], h3 = H[3], h4 = H[4], h5 = H[5], h6 = H[6], h7 = H[7], h8 = H[8];
    enum { SC_BATCH = 16 };
    while (i + SC_BATCH <= n) {
        double xs[SC_BATCH], ys[SC_BATCH], fxs[SC_BATCH], fys[SC_BATCH];
        double p0[SC_BATCH], pd[SC_BATCH], q0[SC_BATCH], qd[SC_BATCH];
        const uint8_t *ptrs[SC_BATCH];
        for (int j = 0; j < SC_BATCH; j++) {
            const int k = i + j;
            const double iz = 1.0 / (h6 * u[k] + h7 * v[k] + h8);
            xs[j] = (h0 * u[k] + h1 * v[k] + h2) * iz;
            ys[j] = (h3 * u[k] + h4 * v[k] + h5) * iz;
        }
        if (rawcoords) {
            for (int j = 0; j < SC_BATCH; j++) {
                rawcoords[i + j].x = xs[j];
                rawcoords[i + j].y = ys[j];
            }
        }
        for (int j = 0; j < SC_BATCH; j++) {
            double x = xs[j], y = ys[j];
            x = x >= 0 ? x : 0;
            y = y >= 0 ? y : 0;
            x = x <= xmax ? x : xmax;
            y = y <= ymax ? y : ymax;
            const int x0 = (int)x, y0 = (int)y;
            fxs[j] = x - x0;
            fys[j] = y - y0;
            ptrs[j] = img + (size_t)y0 * stride + x0;
        }
        for (int j = 0; j < SC_BATCH; j++) {
            uint16_t ta, ba;
            memcpy(&ta, ptrs[j], 2), memcpy(&ba, ptrs[j] + stride, 2);
            const int a0 = ta & 255, b0 = ba & 255;
            p0[j] = (double)a0, pd[j] = (double)((ta >> 8) - a0);
            q0[j] = (double)b0, qd[j] = (double)((ba >> 8) - b0);
        }
        if (!invert) {
            for (int j = 0; j < SC_BATCH; j++) {
                const double a = p0[j] + pd[j] * fxs[j], b = q0[j] + qd[j] * fxs[j];
                out[i + j] = a + (b - a) * fys[j];
            }
        } else {
            for (int j = 0; j < SC_BATCH; j++) {
                const double a = p0[j] + pd[j] * fxs[j], b = q0[j] + qd[j] * fxs[j];
                out[i + j] = 255.0 - (a + (b - a) * fys[j]);
            }
        }
        i += SC_BATCH;
    }
    if (i < n) {
        const int m = n - i;
        double xs[SC_BATCH], ys[SC_BATCH], fxs[SC_BATCH], fys[SC_BATCH];
        double p0[SC_BATCH], pd[SC_BATCH], q0[SC_BATCH], qd[SC_BATCH];
        const uint8_t *ptrs[SC_BATCH];
        for (int j = 0; j < m; j++) {
            const int k = i + j;
            const double iz = 1.0 / (h6 * u[k] + h7 * v[k] + h8);
            xs[j] = (h0 * u[k] + h1 * v[k] + h2) * iz;
            ys[j] = (h3 * u[k] + h4 * v[k] + h5) * iz;
        }
        if (rawcoords) {
            for (int j = 0; j < m; j++) {
                rawcoords[i + j].x = xs[j];
                rawcoords[i + j].y = ys[j];
            }
        }
        for (int j = 0; j < m; j++) {
            double x = xs[j], y = ys[j];
            x = x >= 0 ? x : 0;
            y = y >= 0 ? y : 0;
            x = x <= xmax ? x : xmax;
            y = y <= ymax ? y : ymax;
            const int x0 = (int)x, y0 = (int)y;
            fxs[j] = x - x0;
            fys[j] = y - y0;
            ptrs[j] = img + (size_t)y0 * stride + x0;
        }
        for (int j = 0; j < m; j++) {
            uint16_t ta, ba;
            memcpy(&ta, ptrs[j], 2), memcpy(&ba, ptrs[j] + stride, 2);
            const int a0 = ta & 255, b0 = ba & 255;
            p0[j] = (double)a0, pd[j] = (double)((ta >> 8) - a0);
            q0[j] = (double)b0, qd[j] = (double)((ba >> 8) - b0);
        }
        if (!invert) {
            for (int j = 0; j < m; j++) {
                const double a = p0[j] + pd[j] * fxs[j], b = q0[j] + qd[j] * fxs[j];
                out[i + j] = a + (b - a) * fys[j];
            }
        } else {
            for (int j = 0; j < m; j++) {
                const double a = p0[j] + pd[j] * fxs[j], b = q0[j] + qd[j] * fxs[j];
                out[i + j] = 255.0 - (a + (b - a) * fys[j]);
            }
        }
        i += m;
    }
#endif
    for (; i < n; i++) {
        vec2 q = project(H, u[i], v[i]);
        if (rawcoords) rawcoords[i] = q;
        out[i] = sample_bilinear(im, q.x, q.y);
    }
}

static void sample_points(const image_view *im, const double H[9], const double *u, const double *v, int n, double *out) {
    /* The caller fills both coordinate arrays through n-1. For an empty prefix
     * neither the pair loop nor the scalar tail reads a coordinate. */
    sample_points_impl(im, H, u, v, n, out, NULL);
}

/* A tag's cell grid in the frame: the homography from the unit square, through the lens when the view has one (the
 * homography then maps to the plane facing the tag, where the grid is straight). */
typedef struct {
    double H[9];
    int lens;
    lens_frame f;
} quad_map;

static void quad_map_init(const image_view *im, const vec2 q[4], quad_map *m) {
    vec2 plane[4];
    square_to_quad(q, m->H);
    m->lens = 0;
    if (im->lens == NULL || !lens_frame_init(im->lens, q, &m->f, plane, NAPA_LENS_STRAIGHT_PX)) return;
    /* The readings shift the whole tag's edges alike, so they keep the plain grid wherever the lens moves it by too little
     * to matter. The sides' bow doesn't tell: fisheye views squeeze a tag's middle while leaving its sides straight. */
    lens_memo *memo = im->lens->memo;
    double Hp[9], departure = -1;
    square_to_quad(plane, Hp);
    if (memo != NULL && memo->valid && same_corners(q, memo->key)) departure = memo->departure;
    if (departure < 0) {
        static const double at[5][2] = {{0.5, 0}, {1, 0.5}, {0.5, 1}, {0, 0.5}, {0.5, 0.5}};
        departure = 0;
        for (int k = 0; k < 5; k++) {
            const vec2 a = project(Hp, at[k][0], at[k][1]), b = project(m->H, at[k][0], at[k][1]);
            vec2 c;
            if (!lens_from_plane(&m->f, a.x, a.y, &c)) {
                departure = HUGE_VAL;
                break;
            }
            departure = fmax(departure, vec_length(c.x - b.x, c.y - b.y));
        }
        if (memo != NULL && memo->valid && same_corners(q, memo->key)) memo->departure = departure;
    }
    if (departure < NAPA_LENS_BIAS_STRAIGHT_PX) return;
    m->lens = 1;
    memcpy(m->H, Hp, sizeof Hp);
}

/* Whether the lens moves this tag off its plain homography by enough to matter, by quad_map_init's test. A tag it
 * leaves straight reads on the native pixel lattice as it would without a lens. */
static int lens_bends(const image_view *im, const vec2 q[4]) {
    if (im->lens == NULL) return 0;
    quad_map m;
    quad_map_init(im, q, &m);
    return m.lens;
}

static inline vec2 quad_point(const quad_map *m, double u, double v) {
    vec2 p = project(m->H, u, v);
    if (m->lens) {
        vec2 d = {-1, -1}; /* not imaged: read as the frame's corner pixel, like any point outside it */
        lens_from_plane(&m->f, p.x, p.y, &d);
        return d;
    }
    return p;
}

/* Cubic coefficients (power basis in s) through the values at s = 0, 1, 2, 3, for x and y. */
static void cubic_through(const vec2 node[4], vec2 c[4]) {
    const vec2 d1 = {node[1].x - node[0].x, node[1].y - node[0].y};
    const vec2 d2 = {node[2].x - 2 * node[1].x + node[0].x, node[2].y - 2 * node[1].y + node[0].y};
    const vec2 d3 = {node[3].x - 3 * node[2].x + 3 * node[1].x - node[0].x, node[3].y - 3 * node[2].y + 3 * node[1].y - node[0].y};
    c[0] = node[0];
    c[1].x = d1.x - d2.x / 2 + d3.x / 3, c[1].y = d1.y - d2.y / 2 + d3.y / 3;
    c[2].x = (d2.x - d3.x) / 2, c[2].y = (d2.y - d3.y) / 2;
    c[3].x = d3.x / 6, c[3].y = d3.y / 6;
}

/* Sample 4 <= n <= 64 points (u, v) of the square, evenly spaced along one line of it. Through a lens, four of them are projected
 * and the rest follow the cubic through those, which over the short lines this reads is as good as projecting each. */
static void quad_sample_line(const image_view *im, const quad_map *m, const double *u, const double *v, int n, double *out, vec2 *raw) {
    if (!m->lens) {
        sample_points_impl(im, m->H, u, v, n, out, raw);
        return;
    }
    vec2 node[4], c[4];
    for (int k = 0; k < 4; k++) node[k] = quad_point(m, u[0] + (u[n - 1] - u[0]) * k / 3, v[0] + (v[n - 1] - v[0]) * k / 3);
    cubic_through(node, c);
    /* The cubic in the sample index (s = 3 i / (n - 1)), stepped by forward differences, then read like a homography's. */
    const double h = 3.0 / (n - 1), a1x = c[1].x * h, a2x = c[2].x * h * h, a3x = c[3].x * h * h * h;
    const double a1y = c[1].y * h, a2y = c[2].y * h * h, a3y = c[3].y * h * h * h;
    double x = c[0].x, y = c[0].y, f1x = a1x + a2x + a3x, f1y = a1y + a2y + a3y, f2x = 2 * a2x + 6 * a3x, f2y = 2 * a2y + 6 * a3y;
    const double f3x = 6 * a3x, f3y = 6 * a3y;
    double xs[64], ys[64];
    for (int i = 0; i < n; i++) {
        xs[i] = x, ys[i] = y;
        x += f1x, y += f1y, f1x += f2x, f1y += f2y, f2x += f3x, f2y += f3y;
    }
    static const double identity[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    sample_points_impl(im, identity, xs, ys, n, out, raw);
}


/* Non-mutating median of an even number of finite samples, 2 <= n <= 68.
 * Partition into separate buffers; repeated values occupy the pivot's equal range. */
static double median_even(const double *v, int n) {
    double buf[3][68];
    const double *src = v;
    int m = n, k = n / 2 - 1, cur = -1;
    double above = HUGE_VAL; /* the least value dropped above the range so far */
    for (;;) {
        const double p = src[m / 2];
        const int lo_b = cur == 0 ? 1 : 0, hi_b = cur == 2 || cur < 0 ? 1 : 2; /* the buffers src isn't */
        double *lo = buf[lo_b], *hi = buf[hi_b];
        int nl = 0, nh = 0;
        for (int i = 0; i < m; i++) {
            const double x = src[i];
            lo[nl] = x, hi[nh] = x;
            nl += x < p, nh += x > p;
        }
        const int ne = m - nl - nh; /* at least 1: the pivot itself */
        if (k < nl) {
            above = p, src = lo, m = nl, cur = lo_b;
        } else if (k < nl + ne) {
            double next = above;
            if (k + 1 < nl + ne) next = p;
            else
                for (int i = 0; i < nh; i++) next = hi[i] < next ? hi[i] : next;
            return 0.5 * (p + next);
        } else {
            k -= nl + ne, src = hi, m = nh, cur = hi_b;
        }
    }
}

/* Whether the set bits of a code difference (bits as the family's cells) form one 8-connected group. */
static int errors_connected(const family_layout *L, uint64_t diff) {
    if (napa_popcount64(diff) <= 1) return 1;
    uint64_t reached = diff & (~diff + 1), last = 0;
    while (reached != last) {
        last = reached;
        for (int k = 0; k < L->nbits; k++)
            if (reached >> (L->nbits - 1 - k) & 1) reached |= L->near[k] & diff;
    }
    return reached == diff;
}

/* Centre of mass of the strongest falling (white to black going along the profile) or rising
 * gradient lobe in prof[from..to], the same estimator fit_sides uses. Returns -1 if there is none. */
static double lobe_centroid(const double *prof, int from, int to, int falling) {
    double g[64], best = 0;
    int bj = -1;
    for (int j = from; j <= to; j++) {
        g[j] = falling ? prof[j - 1] - prof[j + 1] : prof[j + 1] - prof[j - 1];
        if (g[j] > best) best = g[j], bj = j;
    }
    if (bj < 0) return -1;
    int jl = bj, jr = bj;
    while (jl > from && g[jl - 1] > 0.05 * best) jl--;
    while (jr < to && g[jr + 1] > 0.05 * best) jr++;
    double sg = 0, sj = 0;
    for (int j = jl; j <= jr; j++) sg += g[j], sj += g[j] * j;
    return sj / sg;
}

/* The value at rank k (0-based) in sorted order of a[0..n), without mutating a.
 * Scratch must hold n doubles. Exact selection: the same element a sort would place there. */
static double select_kth(const double *a, int n, int k, double *scratch) {
    memcpy(scratch, a, (size_t)n * sizeof(double));
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        const double p = scratch[(lo + hi) / 2];
        int i = lo, j = hi;
        while (i <= j) {
            while (scratch[i] < p) i++;
            while (scratch[j] > p) j--;
            if (i <= j) { const double t = scratch[i]; scratch[i] = scratch[j]; scratch[j] = t; i++; j--; }
        }
        if (k <= j) hi = j;
        else if (k >= i) lo = i;
        else break;
    }
    return scratch[k];
}

/* Sample from half a cell outside the outline to the payload centre. Skip dark payloads before
 * gathering the rest of the profile: they cannot measure the border's inner edge. */
static int border_profile(const image_view *im, const quad_map *M, const family_layout *L, int side, int c, double mid,
                          double prof[BORDER_PROFILE_SAMPLES], vec2 pts[BORDER_PROFILE_SAMPLES]) {
    enum { N = BORDER_PROFILE_SAMPLES };
    const double *depth = L->border_depth[side == 1 || side == 2];
    const double along = L->cell_center[L->outer + c + 1];
    const int horizontal = side == 0 || side == 2;
    vec2 pc = horizontal ? quad_point(M, along, depth[N - 1]) : quad_point(M, depth[N - 1], along);
    double payload = sample_bilinear(im, pc.x, pc.y);
    if (payload < mid) return 0;
    double fixed[N - 1];
    for (int j = 0; j < N - 1; j++) fixed[j] = along;
    quad_sample_line(im, M, horizontal ? fixed : depth, horizontal ? depth : fixed, N - 1, prof, pts);
    pts[N - 1] = pc;
    prof[N - 1] = payload;
    return 1;
}

/* Clipping (or any symmetric edge bias) shrinks every black region by delta: the outline by delta
 * per side and the one-cell border by 2 * delta. Measuring the border's width where a white payload
 * cell lies inside it gives delta = (cell - width) / 1.75 against the measured outline. Returns the
 * number of border measurements averaged into *delta. */
static int border_bias(const family_layout *L, const image_view *im, const vec2 q[4], double black, double white,
                       double *delta, double *disagreement) {
    enum { N = BORDER_PROFILE_SAMPLES };
    double cell_d[NAPA_BORDER_CELLS_MAX], mean_cell = 0;
    unsigned char cell_side[NAPA_BORDER_CELLS_MAX];
    quad_map M;
    double sum = 0, side_sum[4] = {0, 0, 0, 0};
    int n = 0, side_n[4] = {0, 0, 0, 0};
    quad_map_init(im, q, &M);
    double mid = 0.5 * (black + white);
    for (int side = 0; side < 4; side++) {
        /* grow_quad moves sides along their normals; measure border widths in those same units.
         * A projected cell's direction is generally oblique to its edge under perspective. */
        double nx = q[side].y - q[(side + 1) & 3].y;
        double ny = q[(side + 1) & 3].x - q[side].x;
        double side_len = vec_length(nx, ny);
        nx /= side_len; ny /= side_len;
        for (int c = 1; c < L->width - 1; c++) {
            double prof[N];
            vec2 pts[N];
            if (!border_profile(im, &M, L, side, c, mid, prof, pts)) continue;
            /* Outer edge within half a cell of t = 0, inner edge within half a cell of t = 1. */
            double jo = lobe_centroid(prof, 1, N / 2 - 1, 1), ji = lobe_centroid(prof, N / 2 + 1, N - 2, 0);
            if (jo < 0 || ji < 0) continue;
            vec2 a0 = pts[(int)jo], a1 = pts[(int)jo + 1], b0 = pts[(int)ji], b1 = pts[(int)ji + 1];
            double fo = jo - (int)jo, fi = ji - (int)ji;
            double width_px = fabs((b0.x + (b1.x - b0.x) * fi - a0.x - (a1.x - a0.x) * fo) * nx +
                                   (b0.y + (b1.y - b0.y) * fi - a0.y - (a1.y - a0.y) * fo) * ny);
            vec2 e0 = pts[8], e1 = pts[24]; /* t = 0 and t = 1 */
            double cell_px = fabs((e1.x - e0.x) * nx + (e1.y - e0.y) * ny);
            double d = (cell_px - width_px) / 1.75;
            if (n < NAPA_BORDER_CELLS_MAX) cell_d[n] = d, cell_side[n] = (unsigned char)side;
            n++;
        }
    }
    if (!n) return 0;
    if (n > NAPA_BORDER_CELLS_MAX) n = NAPA_BORDER_CELLS_MAX;
    /* Something lying across the border (a cable, a strap) spoils the cells under it by a large part of a cell, while
     * clipping, gamma and lenses move every cell by nearly the same amount. Leave out cells far from the middle value. */
    double sorted[NAPA_BORDER_CELLS_MAX];
    const double middle_hi = select_kth(cell_d, n, n / 2, sorted);
    const double middle = n & 1 ? middle_hi : 0.5 * (select_kth(cell_d, n, n / 2 - 1, sorted) + middle_hi);
    for (int k = 0; k < 4; k++) mean_cell += 0.25 * vec_length(q[(k + 1) & 3].x - q[k].x, q[(k + 1) & 3].y - q[k].y) / L->cells;
    double reach = NAPA_BORDER_CELL_REACH * mean_cell;
    if (reach < 0.1) reach = 0.1;
    int kept = 0;
    for (int i = 0; i < n; i++) {
        if (fabs(cell_d[i] - middle) > reach) continue;
        sum += cell_d[i], side_sum[cell_side[i]] += cell_d[i], side_n[cell_side[i]]++, kept++;
    }
    n = kept;
    if (!n) return 0;
    *delta = sum / n;
    /* Clipping moves every side alike. Sides that disagree mean the border simply isn't one cell
     * wide (a rasterised tag whose cells were rounded to whole pixels): leave such a tag alone. */
    /* disagreement: the worst side's distance from the mean, as a share of what is allowed (1 = at the limit). */
    *disagreement = 0;
    for (int side = 0; side < 4; side++) {
        if (!side_n[side]) continue;
        const double share = fabs(side_sum[side] / side_n[side] - *delta) / ((0.05 + 0.25 * fabs(*delta)) * L->bias_slack);
        if (share > *disagreement) *disagreement = share;
    }
    return n;
}

/* One line of the square, across fixed and x running along it in cells: (u, v) = (x, across) / cells, or swapped. Through a
 * lens it is the cubic through four projected points, which over one tag is as good as projecting each point. */
typedef struct {
    const quad_map *m;
    int axis;
    double across, cells, x0, inv_step;
    vec2 c[4]; /* the cubic in s = (x - x0) / step */
} quad_line;

static void quad_line_init(quad_line *l, const quad_map *m, int axis, double across, double cells, double x0, double x1) {
    const double step = (x1 - x0) / 3;
    l->m = m, l->axis = axis, l->across = across, l->cells = cells, l->x0 = x0, l->inv_step = 1 / step;
    if (m->lens) {
        vec2 node[4];
        for (int k = 0; k < 4; k++) {
            const double x = (x0 + k * step) / cells;
            node[k] = axis ? quad_point(m, across, x) : quad_point(m, x, across);
        }
        cubic_through(node, l->c);
    }
}

static inline vec2 quad_line_point(const quad_line *l, double x) {
    if (!l->m->lens) return l->axis ? project(l->m->H, l->across, x / l->cells) : project(l->m->H, x / l->cells, l->across);
    const double s = (x - l->x0) * l->inv_step;
    const vec2 p = {l->c[0].x + s * (l->c[1].x + s * (l->c[2].x + s * l->c[3].x)), l->c[0].y + s * (l->c[1].y + s * (l->c[2].y + s * l->c[3].y))};
    return p;
}

/* A tone bias (clipping, gamma under blur) moves every black-white edge of the tag alike, payload
 * edges included. A border that simply is not one cell wide moves only its own inner edge. Measure how far the
 * payload's own edges sit from the cell grid, signed so + means black regions are smaller, in pixels per edge.
 * Edges entering and leaving black are averaged separately so a small grid shift cancels. */
static int payload_bias(const family_layout *L, const image_view *im, const vec2 q[4], double black, double white, double *delta) {
    enum { PER = 3, MAXC = 16 };
    quad_map M;
    double A[2][3][3] = {{{0}}}, B[2][3] = {{0}};
    int n[2] = {0, 0};
    quad_map_init(im, q, &M);
    const double mid = 0.5 * (black + white);
    const int cells = L->cells, steps = (cells - 3) * PER;
    for (int axis = 0; axis < 2; axis++)
        for (int line = 1; line < cells - 1; line++) {
            double prev = 0, xprev = 0, xs[MAXC], px[MAXC];
            int dark_after[MAXC], count = 0;
            const double across = (line + 0.5) / cells;
            quad_line ln;
            quad_line_init(&ln, &M, axis, across, cells, 1.0, cells - 1.0);
            double scan[MAXC * PER + 1], su[MAXC * PER + 1], sv[MAXC * PER + 1];
            if (!M.lens) { /* the scan's points are plain projections: read them two at a time, the same values */
                for (int j = 0; j <= steps; j++) {
                    const double x = 1.5 + (double)j / PER;
                    su[j] = axis ? across : x / cells, sv[j] = axis ? x / cells : across;
                }
                sample_points(im, M.H, su, sv, steps + 1, scan);
            }
            for (int j = 0; j <= steps && count < MAXC; j++) {
                const double x = 1.5 + (double)j / PER;
                double val;
                if (M.lens) {
                    const vec2 p = quad_line_point(&ln, x);
                    val = sample_bilinear(im, p.x, p.y);
                } else val = scan[j];
                if (j > 0 && (prev < mid) != (val < mid)) {
                    double xa = xprev, xb = x, va = prev, vb = val;
                    for (int it = 0; it < 5; it++) {
                        const double xm = 0.5 * (xa + xb);
                        const vec2 pm = quad_line_point(&ln, xm);
                        const double vm = sample_bilinear(im, pm.x, pm.y);
                        if ((vm < mid) == (va < mid)) xa = xm, va = vm; else xb = xm, vb = vm;
                    }
                    xs[count] = vb != va ? xa + (mid - va) / (vb - va) * (xb - xa) : 0.5 * (xa + xb);
                    const vec2 p0 = quad_line_point(&ln, xs[count] - 0.5);
                    const vec2 p1 = quad_line_point(&ln, xs[count] + 0.5);
                    px[count] = vec_length(p1.x - p0.x, p1.y - p0.y);
                    dark_after[count++] = val < mid;
                }
                prev = val, xprev = x;
            }
            for (int k = 0; k < count; k++) {
                const double g = floor(xs[k] + 0.5), off = (xs[k] - g) * px[k];
                if (fabs(xs[k] - g) >= 0.35) continue;
                /* off = a + b (g - centre) + delta * (+1 entering black, -1 leaving it): a and b absorb a shifted or
                 * stretched grid, delta is the part that depends only on which side is black. */
                const double row[3] = {1, g - 0.5 * cells, dark_after[k] ? 1 : -1};
                for (int i = 0; i < 3; i++) {
                    for (int j2 = 0; j2 < 3; j2++) A[axis][i][j2] += row[i] * row[j2];
                    B[axis][i] += row[i] * off;
                }
                n[dark_after[k]]++;
            }
        }
    if (n[0] < 6 || n[1] < 6) return 0;
    double total = 0, weight = 0;
    for (int axis = 0; axis < 2; axis++) {
        double (*mat)[3] = A[axis], *r = B[axis];
        const double det = mat[0][0] * (mat[1][1] * mat[2][2] - mat[1][2] * mat[2][1]) - mat[0][1] * (mat[1][0] * mat[2][2] - mat[1][2] * mat[2][0]) +
                           mat[0][2] * (mat[1][0] * mat[2][1] - mat[1][1] * mat[2][0]);
        if (fabs(det) < 1e-6 * mat[0][0] * mat[1][1] * mat[2][2] || mat[0][0] < 6) continue;
        const double d2 = mat[0][0] * (mat[1][1] * r[2] - r[1] * mat[2][1]) - mat[0][1] * (mat[1][0] * r[2] - r[1] * mat[2][0]) +
                          r[0] * (mat[1][0] * mat[2][1] - mat[1][1] * mat[2][0]);
        total += mat[0][0] * d2 / det, weight += mat[0][0];
    }
    if (weight <= 0) return 0;
    *delta = total / weight;
    return n[0] + n[1];
}

/* Where the dark-to-light edge crosses half level on a short ray through (x, y), as signed distance along the ray. */
static int edge_crossing(const image_view *view, double x, double y, double nx, double ny, double *offset) {
    enum { N = 13 };
    const double start = -NAPA_LOCAL_EDGE_RADIUS, step = 2.0 * NAPA_LOCAL_EDGE_RADIUS / (N - 1);
    double v[N], xs[N], ys[N], best = 0;
    int peak = -1;
    for (int i = 0; i < N; i++) xs[i] = x + (start + step * i) * nx, ys[i] = y + (start + step * i) * ny;
    sample_at(view, xs, ys, N, v);
    for (int i = 2; i < N - 2; i++)
        if (v[i + 1] - v[i - 1] > best) best = v[i + 1] - v[i - 1], peak = i;
    if (peak < 0) return 0;
    double lo = v[peak], hi = v[peak];
    for (int i = peak > 4 ? peak - 4 : 0; i <= peak; i++) if (v[i] < lo) lo = v[i];
    for (int i = peak; i < N && i <= peak + 4; i++) if (v[i] > hi) hi = v[i];
    if (hi - lo < NAPA_LOCAL_EDGE_CONTRAST) return 0;
    const double half = 0.5 * (lo + hi);
    int j = peak;
    while (j > 0 && v[j] > half) j--;
    while (j < N - 1 && v[j + 1] <= half) j++;
    if (j >= N - 1 || v[j + 1] == v[j]) return 0;
    *offset = start + step * j + step * (half - v[j]) / (v[j + 1] - v[j]);
    return 1;
}

/* Robust quadratic y = c0 + c1 u + c2 u^2 through a run of edge samples, with u the distance divided by scale. */
static int fit_edge_run(const double *t, const double *y, int n, double scale, double c[3]) {
    unsigned char keep[NAPA_LOCAL_EDGE_SAMPLES];
    memset(keep, 1, (size_t)n);
    for (int pass = 0; pass < 3; pass++) {
        double a[3][4] = {{0}};
        int used = 0;
        for (int i = 0; i < n; i++) {
            if (!keep[i]) continue;
            const double u = t[i] / scale, b[3] = {1, u, u * u};
            for (int r = 0; r < 3; r++) {
                for (int q = 0; q < 3; q++) a[r][q] += b[r] * b[q];
                a[r][3] += b[r] * y[i];
            }
            used++;
        }
        if (used < 5) return 0;
        if (!solve_3x3(a, c)) return 0;
        if (pass == 2) break;
        double residual[NAPA_LOCAL_EDGE_SAMPLES], sorted[NAPA_LOCAL_EDGE_SAMPLES];
        for (int i = 0; i < n; i++) { /* only the middle residual is read: select it, don't sort */
            const double u = t[i] / scale;
            residual[i] = fabs(y[i] - (c[0] + u * (c[1] + u * c[2])));
        }
        double cutoff = 1.5 * select_kth(residual, n, n / 2, sorted);
        if (cutoff < 0.08) cutoff = 0.08;
        cutoff *= 2.5;
        for (int i = 0; i < n; i++) keep[i] = residual[i] < cutoff;
    }
    return 1;
}

/* The two sides meeting at corner k: their directions, outward normals, and where along them sampling can begin,
 * far enough out that the edges don't blur into each other. */
typedef struct {
    double ux[2], uy[2], nx[2], ny[2], near_end;
} corner_sides;

static int measure_corner_sides(const vec2 q[4], int k, double cell, corner_sides *f) {
    const vec2 c = q[k], ends[2] = {q[(k + 1) & 3], q[(k + 3) & 3]};
    const double mx = 0.25 * (q[0].x + q[1].x + q[2].x + q[3].x), my = 0.25 * (q[0].y + q[1].y + q[2].y + q[3].y);
    for (int e = 0; e < 2; e++) {
        const double len = vec_length(ends[e].x - c.x, ends[e].y - c.y);
        if (len < 1) return 0;
        f->ux[e] = (ends[e].x - c.x) / len, f->uy[e] = (ends[e].y - c.y) / len;
        f->nx[e] = -f->uy[e], f->ny[e] = f->ux[e];
        if (f->nx[e] * (c.x + 5 * f->ux[e] - mx) + f->ny[e] * (c.y + 5 * f->uy[e] - my) < 0)
            f->nx[e] = -f->nx[e], f->ny[e] = -f->ny[e];
    }
    double dot = f->ux[0] * f->ux[1] + f->uy[0] * f->uy[1];
    dot = dot > 1 ? 1 : dot < -1 ? -1 : dot;
    double wedge = 2 * tan(0.5 * acos(dot));
    if (wedge < 0.2) wedge = 0.2;
    f->near_end = 3.5 / wedge;
    if (f->near_end < 0.45 * cell) f->near_end = 0.45 * cell;
    return 1;
}

/* 0 below lo, 1 above hi, straight in between: a decision that fades in instead of switching. */
static inline double fade(double x, double lo, double hi) { return x <= lo ? 0 : x >= hi ? 1 : (x - lo) / (hi - lo); }

/* How far the edges beside the corner sit from where the straight sides say, in pixels (the larger of the two sides). */
static double corner_sides_offset(const image_view *view, const vec2 c, const corner_sides *f, double cell, double shift) {
    double worst = 0;
    for (int e = 0; e < 2; e++) {
        double sum = 0;
        int n = 0;
        for (int i = 0; i < 3; i++) {
            const double d = f->near_end + 1.5 * cell * i;
            double offset;
            if (edge_crossing(view, c.x + d * f->ux[e], c.y + d * f->uy[e], f->nx[e], f->ny[e], &offset))
                sum += offset + shift, n++;
        }
        if (n && fabs(sum / n) > worst) worst = fabs(sum / n);
    }
    return worst;
}

/* Re-find a corner from the two edge runs beside it. A fit along a whole side averages its bow, and a sharp corner
 * magnifies what's left; short runs follow the edges right where they meet. shift is the sides' measured bias. */
static int refit_corner(const image_view *view, const vec2 c, const corner_sides *f, double cell, double shift, double edge_width, vec2 *out) {
    double fits[2][3];
    const double scale = f->near_end + 3 * cell;
    double spacing = 3 * cell / NAPA_LOCAL_EDGE_SAMPLES;
    if (spacing < 1) spacing = 1;
    for (int e = 0; e < 2; e++) {
        double t[NAPA_LOCAL_EDGE_SAMPLES], y[NAPA_LOCAL_EDGE_SAMPLES];
        int n = 0;
        for (double d = f->near_end; d < scale && n < NAPA_LOCAL_EDGE_SAMPLES; d += spacing) {
            double offset;
            if (edge_crossing(view, c.x + d * f->ux[e], c.y + d * f->uy[e], f->nx[e], f->ny[e], &offset))
                t[n] = d, y[n] = offset, n++;
        }
        if (n < 8 || !fit_edge_run(t, y, n, scale, fits[e])) return 0;
        /* A broad ramp can fill the sampled profile and leave only a few crossings. If their fit
         * extrapolates outside the profile at the corner, check the prediction
         * near that end on fresh profiles centered on the fitted edge. The measured crossing should be
         * closer to the predicted line than to the starting side in at least two of three profiles. */
        if (edge_width > 2 * NAPA_LOCAL_EDGE_RADIUS && fabs(fits[e][0]) > NAPA_LOCAL_EDGE_RADIUS) {
            int supported = 0;
            for (int i = 0; i < 3; i++) {
                double d = f->near_end + (i + 0.5) * spacing;
                double u = d / scale, predicted = fits[e][0] + u * (fits[e][1] + u * fits[e][2]);
                double x = c.x + d * f->ux[e] + predicted * f->nx[e];
                double y0 = c.y + d * f->uy[e] + predicted * f->ny[e];
                double offset;
                if (edge_crossing(view, x, y0, f->nx[e], f->ny[e], &offset) &&
                    fabs(offset) < fabs(predicted + offset)) supported++;
            }
            if (supported < 2) return 0;
        }
        fits[e][0] += shift;
    }
    double a = 0, b = 0;
    for (int iter = 0; iter < 10; iter++) {
        const double ua = a / scale, ub = b / scale;
        const double ya = fits[0][0] + ua * (fits[0][1] + ua * fits[0][2]), yb = fits[1][0] + ub * (fits[1][1] + ub * fits[1][2]);
        const double sa = (fits[0][1] + 2 * ua * fits[0][2]) / scale, sb = (fits[1][1] + 2 * ub * fits[1][2]) / scale;
        const double rx = b * f->ux[1] + yb * f->nx[1] - a * f->ux[0] - ya * f->nx[0];
        const double ry = b * f->uy[1] + yb * f->ny[1] - a * f->uy[0] - ya * f->ny[0];
        const double dax = f->ux[0] + sa * f->nx[0], day = f->uy[0] + sa * f->ny[0];
        const double dbx = f->ux[1] + sb * f->nx[1], dby = f->uy[1] + sb * f->ny[1];
        const double det = -dax * dby + dbx * day;
        if (fabs(det) < 1e-6) return 0;
        const double da = (-rx * dby + dbx * ry) / det, db = (dax * ry - day * rx) / det;
        a += da, b += db;
        if (fabs(da) + fabs(db) < 1e-3) break;
    }
    const double ua = a / scale, ya = fits[0][0] + ua * (fits[0][1] + ua * fits[0][2]);
    const double dx = a * f->ux[0] + ya * f->nx[0], dy = a * f->uy[0] + ya * f->ny[0];
    if (!(fabs(a) < 6 && fabs(b) < 6) || !(vec_length(dx, dy) < 4)) return 0;
    out->x = c.x + dx, out->y = c.y + dy;
    return 1;
}

/* Where a strongly curved tag touches a neighbour at a corner (an X-corner on a board seen through a wide
 * lens), lines fitted along the whole side miss the corner. Gradients around an X-corner point at it, so
 * solve for the spot every nearby gradient is orthogonal to the offset from. Returns 1 for a nonsingular fit
 * that stays within the search window. */
static int refine_x_corner(const image_view *view, double *x, double *y) {
    enum { WINDOW = 3 };
    const double start_x = *x, start_y = *y;
    double cx = start_x, cy = start_y;
    for (int iter = 0; iter < 20; iter++) {
        double a = 0, b = 0, c = 0, b1 = 0, b2 = 0;
        for (int j = -WINDOW; j <= WINDOW; j++) {
            for (int i = -WINDOW; i <= WINDOW; i++) {
                double px = cx + i, py = cy + j;
                double tx = sample_bilinear(view, px + 1, py) - sample_bilinear(view, px - 1, py);
                double ty = sample_bilinear(view, px, py + 1) - sample_bilinear(view, px, py - 1);
                double m = exp(-(double)(i * i + j * j) / (WINDOW * WINDOW));
                double gxx = tx * tx * m, gxy = tx * ty * m, gyy = ty * ty * m;
                a += gxx, b += gxy, c += gyy;
                b1 += gxx * i + gxy * j;
                b2 += gxy * i + gyy * j;
            }
        }
        double det = a * c - b * b;
        if (fabs(det) < 1e-6) return 0;
        double dx = (c * b1 - b * b2) / det, dy = (a * b2 - b * b1) / det;
        cx += dx, cy += dy;
        if (fabs(cx - start_x) > WINDOW || fabs(cy - start_y) > WINDOW) return 0;
        if (dx * dx + dy * dy < 1e-4) break;
    }
    *x = cx, *y = cy;
    return 1;
}

/* Move every side of a convex quad outward by d pixels. */
static void grow_quad(const vec2 q[4], double d, vec2 out[4]) {
    double cx = 0, cy = 0, px[4], py[4], dx[4], dy[4];
    for (int k = 0; k < 4; k++) cx += 0.25 * q[k].x, cy += 0.25 * q[k].y;
    for (int k = 0; k < 4; k++) {
        vec2 a = q[k], b = q[(k + 1) & 3];
        double ex = b.x - a.x, ey = b.y - a.y, len = vec_length(ex, ey);
        ex /= len, ey /= len;
        double nx = ey, ny = -ex;
        if ((a.x - cx) * nx + (a.y - cy) * ny < 0) nx = -nx, ny = -ny;
        px[k] = a.x + nx * d, py[k] = a.y + ny * d, dx[k] = ex, dy[k] = ey;
    }
    for (int k = 0; k < 4; k++) {
        int p = (k + 3) & 3;
        double cross = dx[p] * dy[k] - dy[p] * dx[k];
        double t = ((px[k] - px[p]) * dy[k] - (py[k] - py[p]) * dx[k]) / cross;
        out[k].x = px[p] + t * dx[p];
        out[k].y = py[p] + t * dy[p];
    }
}

/* Cell centres of the standard 8-by-8 grid, in border, ring and payload order. */
static const double grid8_border_u[64] = {
    0.0625, 0.1875, 0.3125, 0.4375, 0.5625, 0.6875, 0.8125, 0.9375, 0.0625, 0.9375, 0.0625, 0.9375,
    0.0625, 0.9375, 0.0625, 0.9375, 0.0625, 0.9375, 0.0625, 0.9375, 0.0625, 0.1875, 0.3125, 0.4375,
    0.5625, 0.6875, 0.8125, 0.9375, -0.0625, -0.0625, 0.0625, 0.0625, 0.1875, 0.1875, 0.3125, 0.3125,
    0.4375, 0.4375, 0.5625, 0.5625, 0.6875, 0.6875, 0.8125, 0.8125, 0.9375, 0.9375, 1.0625, 1.0625,
    -0.0625, 1.0625, -0.0625, 1.0625, -0.0625, 1.0625, -0.0625, 1.0625, -0.0625, 1.0625, -0.0625, 1.0625,
    -0.0625, 1.0625, -0.0625, 1.0625,
};
static const double grid8_border_v[64] = {
    0.0625, 0.0625, 0.0625, 0.0625, 0.0625, 0.0625, 0.0625, 0.0625, 0.1875, 0.1875, 0.3125, 0.3125,
    0.4375, 0.4375, 0.5625, 0.5625, 0.6875, 0.6875, 0.8125, 0.8125, 0.9375, 0.9375, 0.9375, 0.9375,
    0.9375, 0.9375, 0.9375, 0.9375, -0.0625, 1.0625, -0.0625, 1.0625, -0.0625, 1.0625, -0.0625, 1.0625,
    -0.0625, 1.0625, -0.0625, 1.0625, -0.0625, 1.0625, -0.0625, 1.0625, -0.0625, 1.0625, -0.0625, 1.0625,
    0.0625, 0.0625, 0.1875, 0.1875, 0.3125, 0.3125, 0.4375, 0.4375, 0.5625, 0.5625, 0.6875, 0.6875,
    0.8125, 0.8125, 0.9375, 0.9375,
};
#ifdef NAPA_LINUX_AARCH64
static const uint8_t grid8_border_index[28] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 23,
    24, 31, 32, 39, 40, 47, 48, 55, 56, 57, 58, 59,
    60, 61, 62, 63,
};
static const double grid8_payload_u[36] = {
    0.1875, 0.3125, 0.4375, 0.5625, 0.6875, 0.8125, 0.1875, 0.3125, 0.4375, 0.5625, 0.6875, 0.8125,
    0.1875, 0.3125, 0.4375, 0.5625, 0.6875, 0.8125, 0.1875, 0.3125, 0.4375, 0.5625, 0.6875, 0.8125,
    0.1875, 0.3125, 0.4375, 0.5625, 0.6875, 0.8125, 0.1875, 0.3125, 0.4375, 0.5625, 0.6875, 0.8125,
};
static const double grid8_payload_v[36] = {
    0.1875, 0.1875, 0.1875, 0.1875, 0.1875, 0.1875, 0.3125, 0.3125, 0.3125, 0.3125, 0.3125, 0.3125,
    0.4375, 0.4375, 0.4375, 0.4375, 0.4375, 0.4375, 0.5625, 0.5625, 0.5625, 0.5625, 0.5625, 0.5625,
    0.6875, 0.6875, 0.6875, 0.6875, 0.6875, 0.6875, 0.8125, 0.8125, 0.8125, 0.8125, 0.8125, 0.8125,
};
static const uint8_t grid8_payload_index[36] = {
    9, 10, 11, 12, 13, 14, 17, 18, 19, 20, 21, 22,
    25, 26, 27, 28, 29, 30, 33, 34, 35, 36, 37, 38,
    41, 42, 43, 44, 45, 46, 49, 50, 51, 52, 53, 54,
};
#endif

/* Read the square's border cells (into grid and border) and the quiet ring half a cell outside them, for
 * the square mapped by H: 28 and 36 samples for an 8-cell square. Black and white are their medians.
 * Returns how many border cells are darker than the midpoint, or -1 if white - black is under
 * min_contrast. */
static int read_border(const family_layout *L, const image_view *im, const double H[9], int min_contrast,
                       double *grid, double *border, double *black_out, double *white_out, double *ring_out) {
    const int W = L->width, o = L->outer, G = L->grid;
    const double *center = L->cell_center + o + 1;
    double ring[4 * 16 + 4], u[4 * 16 + 4], v[4 * 16 + 4];
#ifdef NAPA_LINUX_AARCH64
    if (W == 8 && G == 8 && L->cells == 8.0) {
        double values[64];
        sample_points(im, H, grid8_border_u, grid8_border_v, 64, values);
        const double black = median_even(values, 28), white = median_even(values + 28, 36);
        *black_out = black, *white_out = white;
        if (ring_out != NULL) memcpy(ring_out, values + 28, 36 * sizeof(double));
        memcpy(border, values, 28 * sizeof(double));
        if (white - black < min_contrast) return -1;
        const double threshold = 0.5 * (black + white);
        int dark = 0;
        for (int i = 0; i < 28; i++) dark += values[i] < threshold;
        if (grid != NULL)
            for (int i = 0; i < 28; i++) grid[grid8_border_index[i]] = values[i];
        return dark;
    }
#endif
    int nb = 0, nr = 0;
    for (int r = 0; r < W; r++) {
        for (int c = 0; c < W; c += (r == 0 || r == W - 1) ? 1 : W - 1) {
            u[nb] = center[c], v[nb] = center[r];
            nb++;
        }
    }
    if (nb <= 0) return -1; /* unreachable for valid families; proves u/v are initialized */
    sample_points(im, H, u, v, nb, border);
    for (int r = 0, k = 0; r < W; r++)
        for (int c = 0; c < W; c += (r == 0 || r == W - 1) ? 1 : W - 1) grid[(r + o) * G + c + o] = border[k++];
    for (int i = 0; i < W + 2; i++) {
        u[nr] = center[i - 1], v[nr++] = center[-1];
        u[nr] = center[i - 1], v[nr++] = center[W];
    }
    for (int i = 1; i < W + 1; i++) {
        u[nr] = center[-1], v[nr++] = center[i - 1];
        u[nr] = center[W], v[nr++] = center[i - 1];
    }
    sample_points(im, H, u, v, nr, ring);
    if (ring_out != NULL) memcpy(ring_out, ring, (size_t)nr * sizeof(double));
    double black = median_even(border, nb);
    double white = median_even(ring, nr);
    *black_out = black, *white_out = white;
    if (white - black < min_contrast) return -1;
    double thr = 0.5 * (black + white);
    int dark = 0;
    for (int i = 0; i < nb; i++) dark += border[i] < thr;
    return dark;
}

/* Evaluate two independently weighted lines from the same native profiles.
 * Compare the black rim and the separation of the payload levels before the
 * first code lookup. No family word is needed to score either grid. */
static int prefer_coarse_grid(const image_view *im, const vec2 first[4], const vec2 strong[4],
                              int min_contrast) {
    double H[2][9], contrast[2], midpoint[2];
    int count[2];
    for (int v = 0; v < 2; v++) {
        double values[64];
        square_to_quad(v ? strong : first, H[v]);
        sample_points(im, H[v], grid8_border_u, grid8_border_v, 64, values);
        double black = median_even(values, 28), white = median_even(values + 28, 36);
        contrast[v] = white - black;
        if (contrast[v] < min_contrast) return 0;
        midpoint[v] = (black + white) * 0.5;
        count[v] = 0;
        for (int j = 0; j < 28; j++) count[v] += values[j] < midpoint[v];
        if (!v && count[v] == 28) return 0;
    }
    if (count[1] <= count[0] || count[1] * contrast[1] < count[0] * contrast[0]) return 0;
    /* A fully closed, higher-contrast rim already corroborates the side fit. */
    if (count[1] == 28 && contrast[1] >= contrast[0]) return 1;
    int weak[2] = {0, 0};
    for (int v = 0; v < 2; v++) {
        for (int r = 1; r <= 6; r++) for (int c = 1; c <= 6; c++) {
            vec2 p = project(H[v], (c + 0.5) / 8, (r + 0.5) / 8);
            double z = sample_bilinear(im, p.x, p.y);
            weak[v] += fabs(z - midpoint[v]) < contrast[v] / 8;
        }
    }
    /* A corrected word tolerates few ambiguous cells. Require both a more
     * complete rim and fewer payload centres in the middle quarter of its
     * measured light range before replacing the ordinary line geometry. */
    return weak[1] < weak[0] && weak[1] <= 2;
}

/* The params' min_border_cells counts out of tag36h11's 28 border cells; scale it to the family's. */
static int min_border(const family_layout *L, int min_border_cells) {
    return (min_border_cells * 4 * (L->width - 1) + 14) / 28;
}

/* Fit a local illumination plane with bounded asymmetric least-squares iterations.
 * Mixed samples are biased toward the other colour: downweight dark white-ring samples and
 * bright black-border samples. This estimates local levels; it does not assume a flat exposure. */
static int light_plane(double points[][3], int n, int white, double out[3]) {
    out[0] = out[1] = out[2] = 0;
    for (int pass = 0; pass < 4; pass++) {
        double a[3][4] = {{0}};
        for (int i = 0; i < n; i++) {
            double x[3] = {1, points[i][0], points[i][1]}, value = points[i][2];
            double residual = value - (out[0] + out[1] * x[1] + out[2] * x[2]);
            double weight = pass == 0 ? 1.0 : ((white ? residual < 0 : residual > 0) ? 0.1 : 0.9);
            for (int r = 0; r < 3; r++) {
                for (int c = 0; c < 3; c++) a[r][c] += weight * x[r] * x[c];
                a[r][3] += weight * x[r] * value;
            }
        }
        for (int c = 0; c < 3; c++) {
            int pivot = c;
            for (int r = c + 1; r < 3; r++) if (fabs(a[r][c]) > fabs(a[pivot][c])) pivot = r;
            if (fabs(a[pivot][c]) < 1e-9) return 0;
            for (int k = c; k < 4; k++) { double t = a[c][k]; a[c][k] = a[pivot][k]; a[pivot][k] = t; }
            double scale = a[c][c];
            for (int k = c; k < 4; k++) a[c][k] /= scale;
            for (int r = 0; r < 3; r++) if (r != c) {
                double factor = a[r][c];
                for (int k = c; k < 4; k++) a[r][k] -= factor * a[c][k];
            }
        }
        for (int k = 0; k < 3; k++) out[k] = a[k][3];
    }
    return 1;
}

/* A visible-only fit excludes clamped cell samples and also measures fallback levels from those left. */
static void edge_light_model(const family_layout *L, const double H[9], const vec2 q[4],
                             const double *ring, const double *border, edge_levels *levels, const image_view *visible) {
    double bp[64][3], wp[68][3], b[3], w[3];
    int nb = 0, nw = 0, bi = 0, wi = 0, W = L->width;
    levels->cx = levels->cy = levels->scale = 0;
    for (int k = 0; k < 4; k++) {
        levels->cx += q[k].x * 0.25; levels->cy += q[k].y * 0.25;
        levels->scale += vec_length(q[k].x-q[(k+1)&3].x, q[k].y-q[(k+1)&3].y) * 0.25;
    }
    if (!(levels->scale > 0)) return;
    for (int r = 0; r < W; r++) for (int c = 0; c < W; c += (r == 0 || r == W - 1) ? 1 : W - 1) {
        vec2 pos = project(H, (c+0.5)/L->cells, (r+0.5)/L->cells);
        const double value = border[bi++];
        if (visible != NULL && !sample_is_observed(visible, pos.x, pos.y)) continue;
        bp[nb][0] = (pos.x-levels->cx)/levels->scale; bp[nb][1] = (pos.y-levels->cy)/levels->scale;
        bp[nb][2] = value; nb++;
    }
    for (int i = 0; i < W + 2; i++) for (int side = 0; side < 2; side++) {
        vec2 pos = project(H, (i-0.5)/L->cells, (side ? W+0.5 : -0.5)/L->cells);
        const double value = ring[wi++];
        if (visible != NULL && !sample_is_observed(visible, pos.x, pos.y)) continue;
        wp[nw][0] = (pos.x-levels->cx)/levels->scale; wp[nw][1] = (pos.y-levels->cy)/levels->scale;
        wp[nw][2] = value; nw++;
    }
    for (int i = 1; i < W + 1; i++) for (int side = 0; side < 2; side++) {
        vec2 pos = project(H, (side ? W+0.5 : -0.5)/L->cells, (i-0.5)/L->cells);
        const double value = ring[wi++];
        if (visible != NULL && !sample_is_observed(visible, pos.x, pos.y)) continue;
        wp[nw][0] = (pos.x-levels->cx)/levels->scale; wp[nw][1] = (pos.y-levels->cy)/levels->scale;
        wp[nw][2] = value; nw++;
    }
    if (visible != NULL) {
        if (nb < 3 || nw < 3) return;
        double values[68];
        for (int i = 0; i < nb; i++) values[i] = bp[i][2];
        qsort(values, (size_t)nb, sizeof *values, compare_doubles);
        levels->black = 0.5 * (values[(nb - 1) / 2] + values[nb / 2]);
        for (int i = 0; i < nw; i++) values[i] = wp[i][2];
        qsort(values, (size_t)nw, sizeof *values, compare_doubles);
        levels->white = 0.5 * (values[(nw - 1) / 2] + values[nw / 2]);
        /* Round-off in two independently fitted planes can turn identical levels into a false contrast. */
        if (!(levels->white - levels->black > 1e-9)) return;
    }
    if (light_plane(bp, nb, 0, b) && light_plane(wp, nw, 1, w)) {
        for (int k = 0; k < 3; k++) if (!isfinite(b[k]) || !isfinite(w[k])) return;
        for (int k = 0; k < 4; k++) {
            double x = (q[k].x - levels->cx) / levels->scale, y = (q[k].y - levels->cy) / levels->scale;
            double black = b[0] + b[1] * x + b[2] * y, white = w[0] + w[1] * x + w[2] * y;
            if (!(black >= 0 && white <= 255 && white > black)) return;
        }
        for (int k = 0; k < 3; k++) levels->midpoint[k] = 0.5 * (b[k] + w[k]);
        /* Thin border samples mix with payload under blur. For normal print,
         * use the white quiet ring's spatial drift, retaining both fitted levels.
         * Image inversion does not preserve this multiplicative-light model. */
        if (!L->f->reversed) {
            memcpy(levels->independent_midpoint, levels->midpoint, sizeof levels->midpoint);
            double scale = levels->midpoint[0] / w[0]; /* validated white > black >= 0 at every corner */
            for (int k = 1; k < 3; k++) levels->midpoint[k] = scale * w[k];
        }
        levels->has_model = 1;
    }
}

static NAPA_NOINLINE void refresh_edge_light(const image_view *im, const vec2 q[4], edge_levels *levels, int visible_only) {
    double H[9], grid[256], border[64], ring[68], black, white;
    if (visible_only) {
        levels->black = 255, levels->white = 0;
        levels->has_model = levels->model_pending = 0;
    }
    square_to_quad(q, H);
    const int dark = read_border(levels->model_family, im, H, 0, grid, border, &black, &white, ring);
    if (visible_only || (dark >= 0 && white > black))
        edge_light_model(levels->model_family, H, q, ring, border, levels, visible_only ? im : NULL);
}

/* Keep a decode attempt for the soft decoder if it could be a tiny tag. The cells are the unsharpened samples. */
static void soft_capture(napa_detector *det, const vec2 q[4], double black, double white, const double *grid) {
    const double contrast = white - black;
    if (contrast < NAPA_SOFT_MIN_CONTRAST || contrast > NAPA_SOFT_MAX_CONTRAST) return;
    double side = 0;
    for (int k = 0; k < 4; k++) side += 0.25 * vec_length(q[(k + 1) & 3].x - q[k].x, q[(k + 1) & 3].y - q[k].y);
    if (!(side >= NAPA_SOFT_MIN_SIDE && side <= NAPA_SOFT_MAX_SIDE)) return;
    const double mid = 0.5 * (black + white), half = 0.5 * contrast;
    int dark = 0;
    double brightest = -HUGE_VAL, sum = 0, squares = 0;
    for (int r = 0; r < 8; r++) {
        for (int c = 0; c < 8; c++) {
            double z = (grid[r * 8 + c] - mid) / half;
            if (r == 0 || r == 7 || c == 0 || c == 7) {
                dark += z < 0;
                if (z > brightest) brightest = z;
            } else {
                z = z < -1.5 ? -1.5 : z > 1.5 ? 1.5 : z;
                sum += z, squares += z * z;
            }
        }
    }
    if (dark < NAPA_SOFT_MIN_DARK_BORDER || brightest > NAPA_SOFT_MAX_BORDER_Z) return;
    const double variance = squares / 36 - (sum / 36) * (sum / 36);
    if (variance < NAPA_SOFT_MIN_SPREAD * NAPA_SOFT_MIN_SPREAD || variance > NAPA_SOFT_MAX_SPREAD * NAPA_SOFT_MAX_SPREAD) return;
    if (det->soft_count == det->soft_capacity) {
        const size_t cap = det->soft_capacity ? 2 * det->soft_capacity : 256;
        soft_candidate *grown = (soft_candidate *)realloc(det->soft_candidates, cap * sizeof *grown);
        if (grown == NULL) { det->soft_failed = 1; return; }
        det->soft_candidates = grown, det->soft_capacity = cap;
    }
    soft_candidate *e = &det->soft_candidates[det->soft_count];
    for (int k = 0; k < 4; k++) e->quad[2 * k] = (float)q[k].x, e->quad[2 * k + 1] = (float)q[k].y;
    e->black = (float)black, e->white = (float)white, e->order = (int)det->soft_count;
    for (int k = 0; k < 64; k++) e->grid[k] = (float)grid[k];
    det->soft_count++;
}

static void blocked_capture(napa_detector *det, const vec2 q[4], double black, double white, const double *grid) {
    /* The soft decoder's own test for a dark tag border: without it most candidates aren't tag-like and the search is wasted. */
    if (white - black < NAPA_SOFT_MIN_CONTRAST) return;
    {
        const double mid = 0.5 * (black + white), half = 0.5 * (white - black);
        double brightest = -HUGE_VAL;
        int dark = 0;
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++) {
                if (r != 0 && r != 7 && c != 0 && c != 7) continue;
                const double z = (grid[r * 8 + c] - mid) / half;
                dark += z < 0;
                if (z > brightest) brightest = z;
            }
        if (dark < NAPA_SOFT_MIN_DARK_BORDER || brightest > NAPA_SOFT_MAX_BORDER_Z) return;
    }
    if (det->blocked_count == det->blocked_capacity) {
        const size_t cap = det->blocked_capacity ? 2 * det->blocked_capacity : 256;
        soft_candidate *grown = (soft_candidate *)realloc(det->blocked_candidates, cap * sizeof *grown);
        if (grown == NULL) { det->soft_failed = 1; return; }
        det->blocked_candidates = grown, det->blocked_capacity = cap;
    }
    soft_candidate *e = &det->blocked_candidates[det->blocked_count];
    for (int k = 0; k < 4; k++) e->quad[2 * k] = (float)q[k].x, e->quad[2 * k + 1] = (float)q[k].y;
    e->black = (float)black, e->white = (float)white, e->order = (int)det->blocked_count;
    for (int k = 0; k < 64; k++) e->grid[k] = (float)grid[k];
    det->blocked_count++;
}

/* Each side's non-corner border cells (top, right, bottom, left, unsharpened), as a fraction of the way from the
 * tag's black to its white: about 0 for a true border side. */
static void border_side_levels(const family_layout *L, const double *grid, double black, double white, double side_level[4]) {
    const int W = L->width, o = L->outer, G = L->grid;
    for (int k = 0; k < 4; k++) side_level[k] = 0;
    for (int k = 1; k < W - 1; k++) {
        side_level[0] += grid[o * G + k + o];
        side_level[1] += grid[(k + o) * G + W - 1 + o];
        side_level[2] += grid[(W - 1 + o) * G + k + o];
        side_level[3] += grid[(k + o) * G + o];
    }
    for (int k = 0; k < 4; k++) side_level[k] = (side_level[k] / (W - 2) - black) / (white - black);
}

static void recovery_geometry(const vec2 q[4], double *aspect, double *side, vec2 *center) {
    double length[4];
    center->x = center->y = 0;
    for (int k = 0; k < 4; k++) {
        int j = (k + 1) & 3;
        length[k] = vec_length(q[j].x - q[k].x, q[j].y - q[k].y);
        center->x += q[k].x * .25, center->y += q[k].y * .25;
    }
    double a = .5 * (length[0] + length[2]), b = .5 * (length[1] + length[3]);
    *aspect = a > b ? a / b : b / a;
    *side = (a + b) * .5;
}

static int recovery_supported(const napa_detector *det, const vec2 q[4]) {
    double aspect, side;
    vec2 center;
    recovery_geometry(q, &aspect, &side, &center);
    if (aspect <= 1.5) return 1;
    /* Strongly slanted reads need two similarly sized, similarly slanted
     * ordinary detections nearby. Recoveries never corroborate each other. */
    int support = 0;
    for (int i = 0; i < det->recovery_support_count; i++) {
        const napa_detection *d = &det->recovery_support[i];
        vec2 v[4], other;
        double other_aspect, other_side;
        for (int k = 0; k < 4; k++) v[k].x = d->corners[2 * k], v[k].y = d->corners[2 * k + 1];
        recovery_geometry(v, &other_aspect, &other_side, &other);
        const double distance = vec_length(center.x - other.x, center.y - other.y);
        if (distance <= 8 * side && other_side >= 0.67 * side && other_side <= 1.5 * side &&
            other_aspect >= 0.72 * aspect && other_aspect <= 1.38 * aspect && ++support == 2) return 1;
    }
    return 0;
}

/* Near one pixel per cell, bilinear interpolation suppresses alternating bits. Cubic
 * interpolation retains more contrast. Apply the requested sharpening on the pixel
 * lattice as well, before the samples are unevenly spaced on the projected tag. */
static double tiny_cubic(double a, double b, double c, double d, double t, double gain) {
    double cubic = b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)));
    double left = 2 * b - a - c, right = 2 * c - b - d;
    return cubic + gain * (left + t * (right - left));
}

static double sample_tiny_cell(const image_view *im, vec2 p, double gain) {
    if (!(p.x >= 1 && p.x < im->w - 2 && p.y >= 1 && p.y < im->h - 2))
        return sample_bilinear(im, p.x, p.y);
    int x = (int)p.x, y = (int)p.y;
    double rows[4];
    for (int i = 0; i < 4; i++) {
        const uint8_t *row = im->p + (size_t)(y + i - 1) * im->stride + x - 1;
        rows[i] = tiny_cubic(row[0], row[1], row[2], row[3], p.x - x, gain);
    }
    double value = tiny_cubic(rows[0], rows[1], rows[2], rows[3], p.y - y, gain);
    return im->invert ? 255 - value : value;
}

/* Area divided by the longest edge estimates the least-resolved dimension of a
 * tilted print. If both diagonal midpoints are within a pixel, the perspective
 * term is poorly determined. Project the four corners onto a parallelogram for
 * sampling only, preserving the fitted corners for reporting and refinement. */
static int tiny_sampling_quad(const vec2 q[4], vec2 sample[4], int *oblique, int initial, int sampling) {
    double area = signed_area(q), longest2 = 0;
    for (int k = 0; k < 4; k++) {
        double dx = q[k].x - q[(k + 1) & 3].x, dy = q[k].y - q[(k + 1) & 3].y;
        double length2 = dx * dx + dy * dy;
        if (length2 > longest2) longest2 = length2;
    }
    const double narrow = 8 * NAPA_SMALL_CELL_PX;
    if (!(area * area < narrow * narrow * longest2)) return 0;
    double dx = q[0].x - q[1].x + q[2].x - q[3].x, dy = q[0].y - q[1].y + q[2].y - q[3].y;
    *oblique = longest2 > 2 * fabs(area);
    /* A foreshortened cell whose narrow span covers a native pixel can be
     * sampled directly on its fitted grid. Reserve the anisotropic pixel
     * reconstruction for subpixel pitches with at least fourfold elongation. */
    if (sampling && *oblique && (area * area >= 64 * longest2 || longest2 < 4 * area)) {
        *oblique = 0;
        return 0;
    }
    /* On the preliminary fit, all four sides can have less than a pixel
     * of measurable tilt. Pool both endpoints of each such side to keep
     * a noisy slope estimate from shifting an entire row of payload bits. */
    if (initial && !*oblique) {
        int vertical[4], aligned = 1;
        double edge[4];
        for (int k = 0; k < 4; k++) {
            vec2 a = q[k], b = q[(k + 1) & 3];
            if (fmin(fabs(b.x - a.x), fabs(b.y - a.y)) >= 1) aligned = 0;
            vertical[k] = fabs(b.x - a.x) < fabs(b.y - a.y);
            edge[k] = 0.5 * (vertical[k] ? a.x + b.x : a.y + b.y);
        }
        if (aligned && vertical[0] == vertical[2] && vertical[1] == vertical[3] && vertical[0] != vertical[1]) {
            for (int k = 0; k < 4; k++) {
                int j = (k + 3) & 3;
                sample[k] = vertical[k] ? (vec2){edge[k], edge[j]} : (vec2){edge[j], edge[k]};
            }
            return 1;
        }
    }
    /* If an edge stays within one pixel row or column, keep the measured
     * projective grid: averaging its corners can move a whole row of bits
     * across a pixel boundary. */
    int independent = 1;
    for (int k = 0; k < 4; k++) {
        vec2 a = q[k], b = q[(k + 1) & 3];
        if (fmin(fabs(a.x - b.x), fabs(a.y - b.y)) <= 1) independent = 0;
    }
    if (!*oblique && independent && dx * dx + dy * dy < 4) {
        for (int k = 0; k < 4; k++) {
            double fraction = (k & 1) ? 0.25 : -0.25;
            sample[k].x = q[k].x + fraction * dx;
            sample[k].y = q[k].y + fraction * dy;
        }
    } else {
        memcpy(sample, q, 4 * sizeof *q);
    }
    return 1;
}

/* The quiet ring is often brighter than a white bit surrounded by dark neighbours.
 * Estimate the two payload levels from the same samples, seeded by the rim midpoint. */
static double payload_midpoint(const family_layout *family, const double *grid, double midpoint, int compact) {
    double black = 0, white = 0;
    int dark = 0, light = 0;
    for (int k = 0; k < family->nbits; k++) {
        double v = grid[family->cell[k]];
        /* A sharpened compact cell can overshoot the sensor range. Keep the
         * class means physical without clipping the actual bit margins. */
        if (compact) v = fmin(255, fmax(0, v));
        if (v > midpoint) white += v, light++;
        else black += v, dark++;
    }
    return dark && light ? 0.5 * (black / dark + white / light) : midpoint;
}

/* Measure the outer black rim where it crosses native rows or columns. Across
 * a white-to-black transition the intensity sum estimates the white coverage
 * of two adjacent pixels. Fit a line per side before intersecting the four
 * lines. Very acute intersections amplify small normal errors. */
static int measured_tiny_rim(const image_view *im, const vec2 quad[4], vec2 measured[4], int reporting) {
    double nx[4], ny[4], intercept[4], confidence[4];
    for (int side = 0; side < 4; side++) {
        const vec2 a = quad[side], b = quad[(side + 1) & 3];
        int vertical = fabs(b.y - a.y) > fabs(b.x - a.x);
        double t0 = vertical ? a.y : a.x, t1 = vertical ? b.y : b.x;
        double z0 = vertical ? a.x : a.y, z1 = vertical ? b.x : b.y;
        double span = t1 - t0;
        int along_limit = vertical ? im->h : im->w, across_limit = vertical ? im->w : im->h;
        if (!(fabs(span) >= 4 && fabs(span) <= 256 &&
              (reporting || (t0 >= 0 && t1 >= 0 && t0 < along_limit && t1 < along_limit)))) return 0;
        int direction = ((span > 0) != vertical) ? 1 : -1;
        int step = direction * (vertical ? 1 : im->stride);
        double sum_t = 0, sum_z = 0, sum_tt = 0, sum_tz = 0;
        double clearance0 = 0, clearance1 = 0, strength = 0;
        if (reporting) {
            vec2 prev = quad[(side + 3) & 3], next = quad[(side + 2) & 3];
            double px = prev.x - a.x, py = prev.y - a.y, qx = next.x - b.x, qy = next.y - b.y;
            clearance0 = fabs((b.y - a.y) * px - (b.x - a.x) * py) / (fabs(span) * vec_length(px, py));
            clearance1 = fabs((b.y - a.y) * qx - (b.x - a.x) * qy) / (fabs(span) * vec_length(qx, qy));
        }
        int first = (int)fmax(0, ceil(fmin(t0, t1) + 1));
        int last = (int)fmin(along_limit - 1, floor(fmax(t0, t1) - 1));
        int count = 0;
        double sum_w = 0;
        for (int t = first; t <= last; t++) {
            double weight = 1;
            if (reporting) {
                /* A pixel within half a pixel of an adjoining side can straddle
                 * both edges. Its full three-pixel profile is clear at distance 3. */
                double clearance = fmin(fabs(t - t0) * clearance0, fabs(t - t1) * clearance1);
                if (clearance <= 0.5) continue;
                double fraction = fmin(1, (clearance - 0.5) / 2.5);
                weight = fraction * fraction;
            }
            double z = z0 + (t - t0) * (z1 - z0) / span;
            if (!(z >= 2.5 && z < across_limit - 3.5)) {
                if (reporting) continue;
                return 0;
            }
            int center = (int)floor(z + 0.5);
            const uint8_t *p = im->p + (size_t)(vertical ? t : center) * im->stride + (vertical ? center : t);
            int v[7];
            for (int k = 0; k < 7; k++) v[k] = p[(int64_t)(k - 3) * step] ^ (im->invert ? 255 : 0);
            double white = fmax(v[0], fmax(v[1], v[2])), black = fmin(v[3], fmin(v[4], v[5]));
            if (white - black < 20) continue;
            double mid = 0.5 * (white + black);
            int k = 1;
            while (k < 5 && v[k + 1] > mid) k++;
            if (v[k] < mid || v[k + 1] > mid || v[k] == v[k + 1]) continue;
            if (reporting) {
                /* Coverage divides by contrast, so the inverse variance of the
                 * crossing position is proportional to squared contrast. */
                weight *= (white - black) * (white - black);
                strength += weight * (v[k] - v[k + 1]) / (white - black);
            }
            double coverage = (v[k] + v[k + 1] - 2 * black) / (white - black);
            double offset = k - 3.5 + coverage;
            double along = t - t0, across = center + direction * offset - z0;
            sum_w += weight;
            sum_t += weight * along, sum_z += weight * across;
            sum_tt += weight * along * along, sum_tz += weight * along * across;
            count++;
        }
        if (count < 3) return 0;
        confidence[side] = strength / sum_w;
        double spread = sum_w * sum_tt - sum_t * sum_t;
        if (!(spread > 0)) return 0;
        double slope = (sum_w * sum_tz - sum_t * sum_z) / spread;
        nx[side] = vertical ? 1 : -slope;
        ny[side] = vertical ? -slope : 1;
        intercept[side] = z0 - slope * t0 + (sum_z - slope * sum_t) / sum_w;
    }
    for (int i = 0; i < 4; i++) {
        int j = (i + 3) & 3;
        double det = nx[i] * ny[j] - nx[j] * ny[i];
        if (fabs(det) < 0.1) return 0;
        measured[i].x = (intercept[i] * ny[j] - intercept[j] * ny[i]) / det;
        measured[i].y = (nx[i] * intercept[j] - nx[j] * intercept[i]) / det;
        /* At a projected corner the two lines extrapolate from inside the
         * frame; allow the full profile width in the normal direction. */
        double reach = reporting && !sample_is_observed(im, quad[i].x, quad[i].y) ? 3.0 : 1.5;
        if (!(hypot(measured[i].x - quad[i].x, measured[i].y - quad[i].y) * fabs(det) <= reach)) return 0;
        if (reporting) {
            /* Spread-out transitions carry less information about the crossing.
             * Attenuate the corner displacement using the less certain side. */
            double w = sqrt(fmin(1, fmin(confidence[i], confidence[j])));
            measured[i].x = quad[i].x + w * (measured[i].x - quad[i].x);
            measured[i].y = quad[i].y + w * (measured[i].y - quad[i].y);
        }
    }
    return 1;
}

/* When the border is narrower than two pixels, the payload bleeds into the
 * inner edge samples. A nearly axis-aligned side still covers a common
 * fraction of the outer pixel along its length. Measure that coverage
 * only if the exterior row is light and the border row is uniform. */
static int compact_raster_quad(const image_view *im, const vec2 prior[4], vec2 out[4],
                               double black, double white) {
    const double contrast = white - black;
    if (contrast < 20) return 0;
    memcpy(out, prior, 4 * sizeof *out);
    int axes = 0;
    for (int k = 0; k < 4; k++) {
        int next = (k + 1) & 3;
        vec2 a = prior[k], b = prior[next];
        int vertical = fabs(a.y - b.y) > fabs(a.x - b.x);
        axes |= vertical << k;
        double t0 = vertical ? a.y : a.x, t1 = vertical ? b.y : b.x;
        double z0 = vertical ? a.x : a.y, z1 = vertical ? b.x : b.y;
        if (fabs(z1 - z0) > 2 || fabs(t1 - t0) < 6) return 0;
        int first = (int)ceil(fmin(t0, t1) + 2), last = (int)floor(fmax(t0, t1) - 2);
        int z = (int)floor(0.5 * (z0 + z1) + 0.5);
        int dir = ((t1 > t0) != vertical) ? 1 : -1;
        if (first < 0 || last >= (vertical ? im->h : im->w) || last - first < 2 ||
            z < 3 || z >= (vertical ? im->w : im->h) - 3) return 0;
        int step = dir * (vertical ? 1 : im->stride);
        double side = 0;
        /* The outermost substantially inked row can be either neighbour of
         * the rounded prior. Its adjacent exterior must be a quiet zone. */
        int found = 0;
        for (int i = -1; i <= 1 && !found; i++) {
            int pos = z + i * dir;
            int lo = 255, hi = 0, outside = 255, inside = 255;
            for (int t = first; t <= last; t++) {
                const uint8_t *p = im->p + (size_t)(vertical ? t : pos) * im->stride + (vertical ? pos : t);
                int mask = im->invert ? 255 : 0, v = *p ^ mask;
                if (v < lo) lo = v;
                if (v > hi) hi = v;
                int o = p[-step] ^ mask, n = p[step] ^ mask;
                if (o < outside) outside = o;
                if (n < inside) inside = n;
            }
            if (outside < white - 0.1 * contrast || hi - lo > 0.1 * contrast ||
                lo > white - 0.1 * contrast || inside > black + 0.2 * contrast) continue;
            side = pos + dir * (fmin(1, fmax(0, (lo - black) / contrast)) - 0.5);
            found = 1;
        }
        if (!found) return 0;
        if (vertical) out[k].x = out[next].x = side;
        else out[k].y = out[next].y = side;
    }
    return axes == 5 || axes == 10;
}

/* Recover cell levels from the original pixels of an under-resolved grid. A pixel
 * sees a bilinear mixture of four cell centres. Accumulate its least-squares
 * normal equations locally: each centre couples only to its eight neighbours.
 * The ordinary interpolated read seeds cells without enough native support. */
static NAPA_NOINLINE void unmix_tiny_payload(const image_view *im, const double H[9], double grid[64],
                                             int compact, double black, double white, const family_layout *family,
                                             const uint64_t *measured_code, double *binary_threshold) {
    vec2 a = project(H, 0.5, 0), b = project(H, 0.5, 1);
    vec2 c = project(H, 0, 0.5), d = project(H, 1, 0.5);
    double dv = (b.x-a.x)*(b.x-a.x) + (b.y-a.y)*(b.y-a.y);
    double du = (d.x-c.x)*(d.x-c.x) + (d.y-c.y)*(d.y-c.y);
    if (!compact && fmax(du, dv) < 4 * fmin(du, dv)) return;
    double x0 = im->w, y0 = im->h, x1 = 0, y1 = 0;
    for (int k = 0; k < 4; k++) {
        vec2 p = project(H, k == 1 || k == 2, k >= 2);
        x0 = fmin(x0, p.x), x1 = fmax(x1, p.x);
        y0 = fmin(y0, p.y), y1 = fmax(y1, p.y);
    }
    if (!(x0 >= 0 && x1 < im->w && y0 >= 0 && y1 < im->h &&
          (x1 - x0 + 1) * (y1 - y0 + 1) < 8192)) return;
    double normal[64][9] = {{0}}, observations[64] = {0};
    int xmin = (int)ceil(x0), xmax = (int)x1, ymin = (int)ceil(y0), ymax = (int)y1;
    for (int y = ymin; y <= ymax; y++) {
        for (int x = xmin; x <= xmax; x++) {
            double ax = H[0] - x * H[6], bx = H[1] - x * H[7];
            double ay = H[3] - y * H[6], by = H[4] - y * H[7];
            double dx = x - H[2], dy = y - H[5], det = ax * by - bx * ay;
            if (fabs(det) <= 1e-10) continue;
            double u = 8 * (by * dx - bx * dy) / det - 0.5, v = 8 * (ax * dy - ay * dx) / det - 0.5;
            if (!(u >= 0 && u < 7 && v >= 0 && v < 7)) continue;
            int col = (int)u, row = (int)v;
            u -= col, v -= row;
            double weight[4] = {(1-u)*(1-v), u*(1-v), (1-u)*v, u*v};
            double level = im->p[(size_t)y * im->stride + x] ^ (im->invert ? 255 : 0);
            for (int i = 0; i < 4; i++) {
                int cell = (row + (i >> 1)) * 8 + col + (i & 1);
                observations[cell] += weight[i] * level;
                for (int j = 0; j < 4; j++) {
                    int neighbour = 4 + 3 * ((j >> 1) - (i >> 1)) + (j & 1) - (i & 1);
                    normal[cell][neighbour] += weight[i] * weight[j];
                }
            }
        }
    }
    /* The four interpolation weights sum to one, so summing a normal-matrix
     * row gives the fractional number of pixels supporting that cell. Fill
     * only a missing fraction of one native sample with the measured rim ink. */
    if (compact) {
        for (int cell = 0; cell < 64; cell++) {
            if (cell >= 8 && cell < 56 && cell % 8 != 0 && cell % 8 != 7) continue;
            double support = 0;
            for (int k = 0; k < 9; k++) support += normal[cell][k];
            double missing = fmax(0, 1 - support);
            normal[cell][4] += missing;
            observations[cell] += missing * black;
        }
    }
    /* Alternate sweep directions so the solution propagates across the grid
     * from both ends. Nonzero off-diagonals always refer to in-grid neighbours. */
    for (int pass = 0; pass < 4; pass++) {
        for (int n = 0; n < 64; n++) {
            int cell = (pass & 1) ? 63 - n : n;
            if (normal[cell][4] < 0.01) continue;
            double rhs = observations[cell];
            for (int k = 0; k < 9; k++)
                if (k != 4 && normal[cell][k] != 0)
                    rhs -= normal[cell][k] * grid[cell + 8 * (k / 3 - 1) + k % 3 - 1];
            /* Constrain this radiance estimate before it contributes to adjacent cells. */
            grid[cell] = fmin(255, fmax(0, rhs / normal[cell][4]));
        }
    }
    if (binary_threshold != NULL) {
        /* Weak preliminary labels cannot supply the final ink pattern. With
         * native pixel weights fixed, minimize the residual for each cell over
         * the two measured levels, keeping its neighbours at their last bit. */
        double ink = 255, paper = 0, measured[64];
        memcpy(measured, grid, sizeof measured);
        for (int k = 0; k < 64; k++) {
            ink = fmin(ink, grid[k]);
            paper = fmax(paper, grid[k]);
        }
        /* A single unmixed cell can overshoot the paper brightness. When raw
         * preliminary bits are available, use the brighter of the quiet ring
         * and the mean radiance of the cells originally read as white. */
        if (measured_code != NULL) {
            double sum = 0;
            int count = 0;
            for (int k = 0; k < family->nbits; k++) {
                if ((*measured_code >> (family->nbits - 1 - k)) & 1u) {
                    sum += grid[family->cell[k]];
                    count++;
                }
            }
            if (count > 0) paper = fmax(white, sum / count);
        }
        *binary_threshold = 0.5 * (ink + paper);
        for (int k = 0; k < 64; k++) grid[k] = grid[k] > *binary_threshold ? paper : ink;
        for (int pass = 0; pass < 4; pass++) {
            int changed = 0;
            for (int n = 0; n < 36; n++) {
                int k = pass & 1 ? 35 - n : n;
                int cell = (1 + k / 6) * 8 + 1 + k % 6;
                if (normal[cell][4] < 0.01) continue;
                double rhs = observations[cell];
                for (int j = 0; j < 9; j++)
                    if (j != 4 && normal[cell][j] != 0)
                        rhs -= normal[cell][j] * grid[cell + 8 * (j / 3 - 1) + j % 3 - 1];
                measured[cell] = fmin(paper, fmax(ink, rhs / normal[cell][4]));
                double bit_level = measured[cell] > *binary_threshold ? paper : ink;
                changed |= grid[cell] != bit_level;
                grid[cell] = bit_level;
            }
            if (!changed) break;
        }
        /* Report photometric margins from the measurements that chose each bit. */
        memcpy(grid, measured, sizeof measured);
    }
}

/* A compact cell spans at most two native pixels in area. Model its sampled
 * intensity as background + gain * bit + spill * sum(neighbouring bits).
 * The first fit supplies the provisional print orientation. Only neighbours
 * are subtracted from a final sample; the centre bit is measured anew. */
static NAPA_NOINLINE double compact_threshold(const family_layout *family, uint64_t prior, uint64_t uncertain,
                                              const double samples[64], double grid[64],
                                              double black, double white, int min_contrast) {
    int light[64] = {0};
    double estimate[64] = {0};
    /* An uncertain label supplies neither a calibration point nor a known
     * neighbour level. Its expected contribution is half of a light cell. */
    for (int k = 0; k < 36; k++) {
        int i = family->cell[k];
        light[i] = (int)((prior >> (35 - k)) & 1);
        estimate[i] = uncertain >> (35 - k) & 1 ? 0.5 : light[i];
    }
    double neighbours[36];
    double normal[3][4] = {{0}}, coeff[3];
    for (int k = 0; k < 36; k++) {
        const int i = family->cell[k];
        neighbours[k] = estimate[i - 8] + estimate[i + 8] + estimate[i - 1] + estimate[i + 1];
        if (uncertain >> (35 - k) & 1) continue;
        const double row[4] = {1, light[i], neighbours[k], samples[i]};
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 4; c++) normal[r][c] += row[r] * row[c];
    }
    double center = 0.5 * (black + white);
    /* A physical 2D separable blur has non-negative dark radiance (allowing two
     * grey levels of quantization), white radiance within the 8-bit dynamic range,
     * and cardinal neighbour spill at most half the centre cell gain (3-tap kernel
     * b <= 1/4). Require at least 12 certain payload cells and mean squared residual
     * below half the squared bit-decision margin (0.5 * coeff[1])^2; a quad pulled
     * onto an inner border fails this fit and keeps the unbiased rim midpoint
     * instead of fitting a split to the prior. */
    if (!(solve_3x3(normal, coeff) && coeff[0] >= -2 && coeff[1] > min_contrast &&
          coeff[0] + coeff[1] <= 265 && coeff[2] >= 0 && 2 * coeff[2] <= coeff[1]))
        return center;
    double sse = 0;
    int n_fit = 0;
    for (int k = 0; k < 36; k++) {
        if (uncertain >> (35 - k) & 1) continue;
        const int i = family->cell[k];
        const double residual = samples[i] - (coeff[0] + coeff[1] * light[i] + coeff[2] * neighbours[k]);
        sse += residual * residual;
        n_fit++;
    }
    if (!(n_fit >= 12 && 8 * sse <= n_fit * coeff[1] * coeff[1])) return center;
    center = coeff[0] + 0.5 * coeff[1];
    for (int k = 0; k < 36; k++) {
        const int i = family->cell[k];
        grid[i] = samples[i] - coeff[2] * neighbours[k];
    }

    /* Only move the threshold into a measured gap if it better separates the
     * two provisional classes. Bound the adjustment by half the distance
     * from the rim midpoint to either class. Keep the nominal threshold on ties. */
    struct { double value; int light; } ordered[36];
    int errors = 0, best = 0, count = 0;
    for (int k = 0; k < 36; k++) {
        const int i = family->cell[k];
        const double value = grid[i];
        if (uncertain >> (35 - k) & 1) continue;
        best += (value > center) != light[i];
        errors += !light[i]; /* every cell is light with the threshold below all samples */
        int j = count++;
        while (j > 0 && ordered[j - 1].value > value) {
            ordered[j] = ordered[j - 1];
            j--;
        }
        ordered[j].value = value;
        ordered[j].light = light[i];
    }
    double threshold = center;
    for (int k = 0; k + 1 < count; k++) {
        errors += ordered[k].light ? 1 : -1;
        if (errors > best || ordered[k].value == ordered[k + 1].value) continue;
        double split = 0.5 * (ordered[k].value + ordered[k + 1].value);
        double distance = fabs(split - center);
        if (distance <= 0.25 * (white - black) && (errors < best || distance < fabs(threshold - center))) {
            best = errors;
            threshold = split;
        }
    }
    return threshold;
}

/* Along a compact print aligned with the sensor axes, all pixels in a column
 * mix the same two cell columns. The same holds for rows. Estimate the two
 * separable mixtures from the pixels before looking up any dictionary word. */
enum { COMPACT_SAMPLES = 24 };
typedef struct {
    int count, first, cell[COMPACT_SAMPLES];
    double fraction[COMPACT_SAMPLES];
} compact_axis;

static int compact_axis_samples(double start, double end, int extent, compact_axis *axis) {
    double pitch = (end - start) / 8;
    if (fabs(end - start) < 6 || fabs(end - start) > COMPACT_SAMPLES) return 0;
    double first_center = start + 0.5 * pitch, last_center = end - 0.5 * pitch;
    double low = fmin(first_center, last_center), high = fmax(first_center, last_center);
    if (low < 0 || high >= extent - 1) return 0;
    axis->first = (int)ceil(low);
    axis->count = (int)ceil(high) - axis->first;
    for (int i = 0; i < axis->count; i++) {
        double offset = (axis->first + i - start) / pitch - 0.5;
        int cell = (int)floor(offset);
        if (cell < 0 || cell > 6) return 0;
        axis->cell[i] = cell;
        axis->fraction[i] = offset - cell;
    }
    return axis->count >= 6;
}

/* With the opposite axis and ink pattern fixed, the least-squares mixture for
 * a column (or row) is a single projection. Flat profiles provide no slope. */
static void estimate_axis_fractions(compact_axis *along, const compact_axis *across, int column,
                                    const double bits[64], double pixels[][COMPACT_SAMPLES]) {
    int step = column ? 1 : 8, other_step = column ? 8 : 1;
    for (int i = 0; i < along->count; i++) {
        double numerator = 0, denominator = 0;
        for (int j = 0; j < across->count; j++) {
            int k = along->cell[i] * step + across->cell[j] * other_step;
            double f = across->fraction[j];
            double a = bits[k] + f * (bits[k + other_step] - bits[k]);
            double b = bits[k + step] + f * (bits[k + step + other_step] - bits[k + step]);
            double observed = column ? pixels[j][i] : pixels[i][j];
            numerator += (observed - a) * (b - a);
            denominator += (b - a) * (b - a);
        }
        if (denominator > 0) {
            const double fraction = numerator / denominator;
            along->fraction[i] = fraction > 0 ? (fraction < 1 ? fraction : 1) : 0;
        }
    }
}

/* Native pixels between the payload cell centres of an axis-aligned compact
 * grid, scaled from the darkest sample to paper, with the two cells that each
 * pixel column and row mixes. */
typedef struct {
    compact_axis cols, rows;
    double pixels[COMPACT_SAMPLES][COMPACT_SAMPLES], black, white, upper_midpoint;
} aligned_mixture;

static int aligned_mixture_samples(const image_view *im, const vec2 q[4], double rim_ink, double white, int contrast,
                                   aligned_mixture *m) {
    int vertical = q[0].x == q[1].x;
    if (vertical ? (q[0].y != q[3].y || q[2].x != q[3].x || q[1].y != q[2].y)
                 : (q[0].y != q[1].y || q[0].x != q[3].x || q[2].y != q[3].y || q[1].x != q[2].x)) return 0;
    compact_axis *cols = &m->cols, *rows = &m->rows;
    if (!compact_axis_samples(vertical ? q[0].y : q[0].x, vertical ? q[1].y : q[1].x,
                              vertical ? im->h : im->w, cols) ||
        !compact_axis_samples(vertical ? q[0].x : q[0].y, vertical ? q[3].x : q[3].y,
                              vertical ? im->w : im->h, rows)) return 0;

    double black = 255, paper = 0;
    for (int y = 0; y < rows->count; y++) {
        for (int x = 0; x < cols->count; x++) {
            int u = cols->first + x, v = rows->first + y;
            const uint8_t *row = im->p + (size_t)(vertical ? u : v) * im->stride;
            double value = row[vertical ? v : u] ^ (im->invert ? 255 : 0);
            if (value < black) black = value;
            if (value > paper) paper = value;
            m->pixels[y][x] = value;
        }
    }
    if (paper <= black) return 0;
    white = fmax(white, paper);
    /* Shared-fraction estimation needs actual mixed pixels. A digital crop
     * with ambiguous rim geometry cannot supply subpixel fractions. */
    const double band = fmin(contrast, 0.25 * (paper - black));
    int mixed = 0;
    for (int y = 0; y < rows->count; y++) {
        for (int x = 0; x < cols->count; x++) {
            double value = m->pixels[y][x];
            mixed |= value > black + band && value < paper - band;
            m->pixels[y][x] = (value - black) / (white - black);
        }
    }
    if (!mixed) return 0;
    m->black = black, m->white = white;
    /* Pooling a tilted rim can erase a change of pixel phase along an edge.
     * Trust that approximation only if the payload threshold is consistent
     * with a half-ink mixture: allow one mixed-pixel band above the interior
     * midpoint, or the higher ink estimate from a rim contaminated by paper. */
    m->upper_midpoint = 0.5 * (white + fmax(black + 2 * band, rim_ink));
    return 1;
}

/* A threshold above the half-ink midpoint is consistent with the shared
 * mixtures only when no measured side changes pixel phase along its length. */
static int aligned_mixture_refused(double upper_midpoint, double threshold, const vec2 measured[4]) {
    if (!(threshold > upper_midpoint)) return 0;
    for (int i = 0; i < 4; i++) {
        vec2 a = measured[i], b = measured[(i + 1) % 4];
        if (fmin(fabs(a.x - b.x), fabs(a.y - b.y)) > 0.5) return 1;
    }
    return 0;
}

/* Classify the payload from first-pass bits. Returns the cells that the
 * samples support, with their levels between ink (0) and paper (1). */
static uint64_t solve_aligned_mixture(aligned_mixture *m, double bits[64], double level_out[64]) {
    compact_axis *cols = &m->cols, *rows = &m->rows;
    uint64_t solved = 0;
    for (int pass = 0; pass < 4; pass++) {
        estimate_axis_fractions(cols, rows, 1, bits, m->pixels);
        estimate_axis_fractions(rows, cols, 0, bits, m->pixels);
        double correction[64] = {0}, normal[64][9] = {{0}};
        for (int y = 0; y < rows->count; y++) {
            for (int x = 0; x < cols->count; x++) {
                int k = 8 * rows->cell[y] + cols->cell[x];
                int at[4] = {k, k + 1, k + 8, k + 9};
                double u = cols->fraction[x], v = rows->fraction[y];
                double weights[4] = {(1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v};
                double residual = m->pixels[y][x];
                for (int j = 0; j < 4; j++) residual -= weights[j] * bits[at[j]];
                for (int j = 0; j < 4; j++) {
                    correction[at[j]] += weights[j] * residual;
                    for (int b = 0; b < 4; b++) {
                        int offset = 4 + 3 * ((b >> 1) - (j >> 1)) + (b & 1) - (j & 1);
                        normal[at[j]][offset] += weights[j] * weights[b];
                    }
                }
            }
        }
        /* Classify each cell using its own measured residual with its three
         * neighbours held fixed. Unsupported cells keep the original read. */
        int changed = 0;
        for (int y = 1; y < 7; y++) {
            for (int x = 1; x < 7; x++) {
                int k = 8 * y + x;
                if (normal[k][4] <= 0) continue;
                double level = bits[k] + correction[k] / normal[k][4];
                double bit = level > 0.5;
                if (bit != bits[k]) {
                    /* Pixels shared with the next cell must see this decision. */
                    for (int n = 0; n < 9; n++) {
                        int neighbor = k + 8 * (n / 3 - 1) + n % 3 - 1;
                        correction[neighbor] -= normal[k][n] * (bit - bits[k]);
                    }
                    changed = 1;
                }
                bits[k] = bit;
                level_out[k] = level;
                solved |= UINT64_C(1) << k;
            }
        }
        if (!changed) break;
    }
    return solved;
}

/* First-pass payload bits only, on compact axis-aligned grids with mixed pixels.
 * Corners stay fixed. Dictionary, Hamming and border checks still decide acceptance. */
static NAPA_NOINLINE int aligned_payload(const image_view *im, const vec2 q[4], const vec2 measured[4],
                                         double grid[64], double threshold, double rim_ink, double white, int contrast) {
    aligned_mixture m;
    if (!aligned_mixture_samples(im, q, rim_ink, white, contrast, &m) ||
        aligned_mixture_refused(m.upper_midpoint, threshold, measured)) return 0;
    double bits[64] = {0}, level[64]; /* the eight-cell print has a one-cell black border */
    for (int y = 1; y < 7; y++)
        for (int x = 1; x < 7; x++) bits[8 * y + x] = grid[8 * y + x] > threshold;
    const uint64_t solved = solve_aligned_mixture(&m, bits, level);
    for (int y = 1; y < 7; y++)
        for (int x = 1; x < 7; x++) {
            const int k = 8 * y + x;
            if (solved >> k & 1) grid[k] = threshold + (level[k] - 0.5) * (m.white - m.black);
        }
    return 1;
}

enum { COMPACT_GRID_SHARED = 1, COMPACT_GRID_RASTER, COMPACT_GRID_FILTERED_RASTER, COMPACT_GRID_INTEGRATED,
       COMPACT_GRID_UNVERIFIED_RASTER };

/* A straight printed rim provides a one-dimensional step on the native sensor.
 * Store its coverage and the fraction of its signal that reaches either neighbor. */
typedef struct {
    double position, blur, coverage, exterior, variation;
} compact_step;

static int measure_compact_step(const image_view *im, int vertical, int center, int first, int last,
                                int inward, double ink, double span, compact_step *step) {
    const int count = last - first + 1;
    const int extent = vertical ? im->w : im->h;
    if (count < 3 || count > COMPACT_SAMPLES || first < 0 || last >= (vertical ? im->h : im->w) ||
        center < 2 || center >= extent - 2) return 0;

    /* Six strips parallel to the edge, from three pixels outside the expected
     * transition to two inside. Only the outer four need their median and
     * range; the inner two contribute their darkest sample. */
    int strips[6][COMPACT_SAMPLES];
    double low[6], middle[4], spread[4];
    const int mask = im->invert ? 255 : 0;
    for (int k = 0; k < 6; k++) {
        int at = center + (k - 3) * inward;
        if (at < 0) at = 0;
        if (at >= extent) at = extent - 1;
        const uint8_t *p = im->p + (vertical ? (size_t)first * im->stride + at : (size_t)at * im->stride + first);
        const ptrdiff_t stride = vertical ? im->stride : 1;
        int minimum = 255;
        for (int i = 0; i < count; i++) {
            const int value = p[i * stride] ^ mask;
            strips[k][i] = value;
            if (value < minimum) minimum = value;
        }
        low[k] = (minimum - ink) / span;
        if (k >= 4) continue;
        int sorted[COMPACT_SAMPLES];
        for (int i = 0; i < count; i++) {
            const int value = strips[k][i];
            int j = i;
            while (j > 0 && sorted[j - 1] > value) {
                sorted[j] = sorted[j - 1];
                j--;
            }
            sorted[j] = value;
        }
        middle[k] = (.5 * (sorted[(count - 1) / 2] + sorted[count / 2]) - ink) / span;
        spread[k] = (sorted[count - 1] - sorted[0]) / span;
    }

    /* Choose the pixel containing the transition from the three native edge
     * samples. For a blur [a, 1-2a, a] and paper coverage p, the outside,
     * center and inside intensities are 1-a(1-p), a+(1-2a)p and ap.
     * When another dark border clips the quiet strip, the last two samples
     * give p+a and pa independently of that exterior. Three taps hold a
     * blur whose two standard deviations fit their 1.5 pixel half-width:
     * its variance 2a is at most 9/16. Outside and inside then differ by
     * 1-a > 2/3 across the transition: require half of that step. */
    int peak = -1;
    double best = 2;
    for (int k = 2; k <= 4; k++) {
        const double outside = middle[k - 1], edge = low[k], inside = low[k + 1];
        if (fmax(outside - inside, low[k - 1] - edge) < 1.0 / 3) continue;
        const int clipped = low[k - 2] < outside;
        double blur = 1 - outside + inside;
        if (clipped) {
            const double sum = edge + 2 * inside;
            blur = sum - .5 * (sum + sqrt(fmax(0, sum * sum - 4 * inside)));
        }
        blur = fmin(9.0 / 32, fmax(0, blur));
        const double coverage = fmin(1, fmax(0, (edge - blur) / (1 - 2 * blur)));
        const double d0 = outside - (1 - blur * (1 - coverage));
        const double d1 = edge - (blur + (1 - 2 * blur) * coverage), d2 = inside - blur * coverage;
        /* A clipped exterior can only darken the outside sample. */
        const double error = (clipped && d0 < 0 ? 0 : d0 * d0) + d1 * d1 + d2 * d2;
        if (error < best) {
            peak = k;
            best = error;
            step->blur = blur;
            step->position = center + inward * (k - 3 + coverage - .5);
        }
    }
    /* Along a straight rim the outside strip is constant up to two grey
     * levels of quantization and the payload it sees through two blur taps. */
    if (peak < 0 || spread[peak - 1] > 2 / span + step->blur * step->blur) return 0;
    step->coverage = (step->position - center) * inward - peak + 3.5;
    step->exterior = middle[peak - 2];

    /* On a straight rim, the adjacent payload can brighten the same locations
     * in the edge profile, by no more than it brightens the inner strip.
     * Measure the remaining variation along the edge. */
    double sx = 0, sy = 0, sxx = 0, sxy = 0, inner[COMPACT_SAMPLES], edge[COMPACT_SAMPLES];
    const double per_span = 1 / span;
    for (int i = 0; i < count; i++) {
        const double x = inner[i] = (strips[peak + 1][i] - ink) * per_span;
        const double y = edge[i] = (strips[peak][i] - ink) * per_span;
        sx += x; sy += y; sxx += x * x; sxy += x * y;
    }
    const double denominator = count * sxx - sx * sx;
    const double slope = denominator > 1e-6 ? fmin(1, fmax(0, (count * sxy - sx * sy) / denominator)) : 0;
    double minimum = 2, maximum = -2;
    for (int i = 0; i < count; i++) {
        const double value = edge[i] - slope * inner[i];
        if (value < minimum) minimum = value;
        if (value > maximum) maximum = value;
    }
    step->variation = maximum - minimum;
    return 1;
}

/* Each native pixel integrates a known fraction of the adjacent cell intervals.
 * Least squares over one sensor profile recovers the six payload cells of that
 * axis: `inverse` is the inverse of the normal matrix of those weights. Its
 * diagonal is the variance gain of independent sensor noise in each cell. */
typedef struct {
    int first, count;
    double weight[COMPACT_SAMPLES][6], quiet[COMPACT_SAMPLES], inverse[6][6];
} compact_aperture;

static int measure_compact_aperture(compact_step a, compact_step b, compact_aperture *axis) {
    axis->first = (int)ceil(a.position + .5);
    axis->count = (int)floor(b.position - .5) - axis->first + 1;
    const double pitch = (b.position - a.position) / 8, blur = .5 * (a.blur + b.blur);
    if (axis->count < 6 || axis->count > COMPACT_SAMPLES) return 0; /* six cells need six samples */
    /* Area of each of the eight cell intervals inside the pixels from one
     * before the first profile sample to one after the last. */
    double overlap[COMPACT_SAMPLES + 2][8];
    for (int i = 0; i < axis->count + 2; i++) {
        const int at = axis->first + i - 1;
        for (int j = 0; j < 8; j++) {
            const double lo = a.position + j * pitch, hi = lo + pitch;
            const double left = at - .5 > lo ? at - .5 : lo, right = at + .5 < hi ? at + .5 : hi;
            overlap[i][j] = right > left ? right - left : 0;
        }
    }
    for (int i = 0; i < axis->count; i++) {
        double covered = 0;
        for (int j = 0; j < 8; j++) {
            const double weight = blur * overlap[i][j] + (1 - 2 * blur) * overlap[i + 1][j] + blur * overlap[i + 2][j];
            if (j > 0 && j < 7) axis->weight[i][j - 1] = weight;
            covered += weight;
        }
        axis->quiet[i] = 1 - covered;
    }
    /* Cholesky factor of the normal matrix. The square of each diagonal entry
     * is the support left to that cell once the preceding cells are solved. */
    double lower[6][6], reduced[6][6];
    for (int j = 0; j < 6; j++)
        for (int i = j; i < 6; i++) {
            double sum = 0;
            for (int n = 0; n < axis->count; n++) sum += axis->weight[n][i] * axis->weight[n][j];
            for (int k = 0; k < j; k++) sum -= lower[i][k] * lower[j][k];
            if (i > j) lower[i][j] = sum / lower[j][j];
            else if (sum < 1e-9) return 0; /* no sample holds this cell */
            else lower[j][j] = sqrt(sum);
        }
    for (int j = 0; j < 6; j++)
        for (int i = j; i < 6; i++) {
            double sum = i == j;
            for (int k = j; k < i; k++) sum -= lower[i][k] * reduced[k][j];
            reduced[i][j] = sum / lower[i][i];
        }
    for (int i = 0; i < 6; i++)
        for (int j = 0; j <= i; j++) {
            double sum = 0;
            for (int k = i; k < 6; k++) sum += reduced[k][i] * reduced[k][j];
            axis->inverse[i][j] = axis->inverse[j][i] = sum;
        }
    return 1;
}

/* A rigid translation of an integer raster gives every native pixel the same
 * four mixing weights. Keep the digital sampling policy when those weights
 * account for the measured ink and paper to within two grey levels: half a
 * level of rounding in the sample and in the ink level, and one in the span. */
static int translated_binary_raster(const image_view *im, const compact_step rim[4], int ink, double span) {
    double fx = rim[0].position + .5 - floor(rim[0].position + .5);
    double fy = rim[2].position + .5 - floor(rim[2].position + .5);
    const int reverse_x = fx > .5, reverse_y = fy > .5;
    fx = fmin(fx, 1 - fx); fy = fmin(fy, 1 - fy);
    const int x0 = (int)ceil(rim[0].position + .5), x1 = (int)floor(rim[1].position - .5);
    const int y0 = (int)ceil(rim[2].position + .5), y1 = (int)floor(rim[3].position - .5);
    const int width = x1 - x0 + 1, height = y1 - y0 + 1;
    if (width < 6 || height < 6 || width > COMPACT_SAMPLES || height > COMPACT_SAMPLES) return 0;
    const double dominant = (1 - fx) * (1 - fy) * span;
    uint8_t previous[COMPACT_SAMPLES + 1] = {0};
    for (int j = 0; j < height; j++) {
        const int y = reverse_y ? y1 - j : y0 + j;
        int left = 0, diagonal = 0;
        for (int i = 1; i <= width; i++) {
            const int x = reverse_x ? x1 - i + 1 : x0 + i - 1;
            const double sample = (im->p[(size_t)y * im->stride + x] ^ (im->invert ? 255 : 0)) - ink;
            const double neighbors = span * (fx * (1 - fy) * left + (1 - fx) * fy * previous[i] + fx * fy * diagonal);
            const int bit = sample - neighbors > .5 * dominant;
            if (fabs(sample - neighbors - dominant * bit) > 2) return 0;
            diagonal = previous[i];
            previous[i] = (uint8_t)bit;
            left = bit;
        }
    }
    return 1;
}

/* Select the native pixels of a compact rim. The step of each side is sought
 * in the three pixels around its rounded midpoint, with two more strips
 * outside: both ends of a side must lie within a pixel of the midpoint, and
 * the midpoint two pixels inside the frame. */
static int select_compact_frame(const image_view *im, const vec2 q[4], int contrast, int sharpening,
                                compact_frame *frame) {
    double x[2] = {im->w, 0}, y[2] = {im->h, 0};
    for (int i = 0; i < 4; i++) {
        const vec2 a = q[i], b = q[(i + 1) & 3];
        const double dx = fabs(a.x - b.x), dy = fabs(a.y - b.y);
        if (fmin(dx, dy) >= 2) return 0;
        double *edges = dx < dy ? x : y;
        const double at = dx < dy ? .5 * (a.x + b.x) : .5 * (a.y + b.y);
        edges[0] = fmin(edges[0], at); edges[1] = fmax(edges[1], at);
    }
    if (x[0] < 2 || y[0] < 2 || x[1] >= im->w - 2 || y[1] >= im->h - 2 ||
        x[1] - x[0] > COMPACT_SAMPLES || y[1] - y[0] > COMPACT_SAMPLES) return 0;
    /* Reading order: the axis of the first side, the direction of both axes
     * and the half of the print that holds each corner. */
    const int vertical = fabs(q[1].y - q[0].y) > fabs(q[1].x - q[0].x);
    int order = (im->invert != 0) | vertical << 1 | ((vertical ? q[3].x : q[1].x) < q[0].x) << 2 |
                ((vertical ? q[1].y : q[3].y) < q[0].y) << 3;
    for (int i = 0; i < 4; i++)
        order |= (q[i].x < .5 * (x[0] + x[1])) << (4 + 2 * i) | (q[i].y < .5 * (y[0] + y[1])) << (5 + 2 * i);
    frame->pixels = im->p;
    frame->width = im->w, frame->height = im->h, frame->stride = im->stride;
    frame->order = order, frame->contrast = contrast, frame->sharpening = sharpening;
    frame->centre[0] = (int)floor(x[0] + .5), frame->centre[1] = (int)floor(x[1] + .5);
    frame->centre[2] = (int)floor(y[0] + .5), frame->centre[3] = (int)floor(y[1] + .5);
    frame->first[0] = (int)ceil(y[0] + 1.5), frame->last[0] = (int)floor(y[1] - 1.5);
    frame->first[1] = (int)ceil(x[0] + 1.5), frame->last[1] = (int)floor(x[1] - 1.5);
    frame->box[0] = (int)floor(x[0]) - 1, frame->box[1] = (int)ceil(x[1]) + 1;
    frame->box[2] = (int)floor(y[0]) - 1, frame->box[3] = (int)ceil(y[1]) + 1;
    return 1;
}

static int measure_compact_rim(const image_view *im, const compact_frame *frame, compact_step rim[4],
                               int *ink_out, int *paper_out, double *exterior_out) {
    const uint8_t mask = im->invert ? 255 : 0;
    const int width = frame->box[1] - frame->box[0] + 1;
    uint8_t darkest = 255, lightest = 0;
    for (int j = frame->box[2]; j <= frame->box[3]; j++) {
        const uint8_t *row = im->p + (size_t)j * im->stride + frame->box[0];
        for (int i = 0; i < width; i++) {
            const uint8_t value = row[i] ^ mask;
            if (value < darkest) darkest = value;
            if (value > lightest) lightest = value;
        }
    }
    const int ink = darkest, paper = lightest;
    const double span = paper - ink;
    if (span < frame->contrast || span == 0) return 0;
    if (!measure_compact_step(im, 1, frame->centre[0], frame->first[0], frame->last[0], 1, ink, span, &rim[0]) ||
        !measure_compact_step(im, 1, frame->centre[1], frame->first[0], frame->last[0], -1, ink, span, &rim[1]) ||
        !measure_compact_step(im, 0, frame->centre[2], frame->first[1], frame->last[1], 1, ink, span, &rim[2]) ||
        !measure_compact_step(im, 0, frame->centre[3], frame->first[1], frame->last[1], -1, ink, span, &rim[3]))
        return 0;
    const double pitch_x = (rim[1].position - rim[0].position) / 8;
    const double pitch_y = (rim[3].position - rim[2].position) / 8;
    const double blur = fmax(fmax(rim[0].blur, rim[1].blur), fmax(rim[2].blur, rim[3].blur));
    double exterior = 0;
    for (int k = 0; k < 4; k++) {
        /* At the edge bin only the inward blur tap can reach beyond the black
         * border, by the part of the next pixel that the border cell leaves
         * to the payload. Two grey levels of quantization and a second blur
         * tap, or one tap of a clipped exterior, account for the rest. An
         * oblique contour also varies along the unexposed samples. */
        const double pitch = k < 2 ? pitch_x : pitch_y;
        const double leakage = blur * fmin(1, fmax(0, 2 - rim[k].coverage - pitch));
        const double noise = 2 / span + blur * fmax(blur, 1 - rim[k].exterior);
        if (rim[k].variation > leakage + noise) return 0;
        exterior = fmax(exterior, rim[k].exterior);
    }
    *ink_out = ink; *paper_out = paper; *exterior_out = exterior;
    return 1;
}

/* The corners of the measured rim in the quad's own order. */
static void compact_rim_corners(const compact_cells *m, vec2 corner[4]) {
    for (int i = 0; i < 4; i++) {
        corner[i].x = m->edge[m->frame.order >> (4 + 2 * i) & 1 ? 0 : 1];
        corner[i].y = m->edge[m->frame.order >> (5 + 2 * i) & 1 ? 2 : 3];
    }
}

/* Classify the measured cells with the pixel mixtures shared along the rim's
 * own rows and columns. A mixture attenuates a cell toward the threshold:
 * only a cell measured below the mean level of the read is classified.
 * Unsupported cells keep their measured level as well. */
static void refine_compact_cells(aligned_mixture *mixture, const float measured[36], float refined[36]) {
    double bits[64] = {0}, level[64], mean = 0;
    for (int k = 0; k < 36; k++) bits[8 * (k / 6) + k % 6 + 9] = measured[k] > 0, mean += fabs(measured[k]) / 36;
    const uint64_t solved = solve_aligned_mixture(mixture, bits, level);
    for (int k = 0; k < 36; k++) {
        const int cell = 8 * (k / 6) + k % 6 + 9;
        refined[k] = (solved >> cell & 1) && fabs(measured[k]) < mean
            ? (float)((level[cell] - 0.5) * (mixture->white - mixture->black)) : measured[k];
    }
}

/* Measure the rim that the frame selects, and whether a translated integer
 * raster explains the pixels inside it. */
static NAPA_NOINLINE void measure_compact_edges(const image_view *im, const compact_frame *frame, compact_cells *m,
                                                compact_step rim[4], double *exterior) {
    m->frame = *frame;
    m->rim = m->cells = m->mixture = 0;
    if (!measure_compact_rim(im, frame, rim, &m->ink, &m->paper, exterior)) return;
    for (int k = 0; k < 4; k++) m->edge[k] = rim[k].position;
    m->rim = translated_binary_raster(im, rim, m->ink, m->paper - m->ink) ? COMPACT_GRID_FILTERED_RASTER
                                                                           : COMPACT_GRID_INTEGRATED;
}

/* Estimate cell levels from the exterior edge response. Each level is stored
 * relative to the decision threshold, so that it holds for any quad that
 * selects the same native pixels. `measured` gives the sides of the quad
 * being read: its threshold must be consistent with the shared mixtures
 * before they refine the cells. */
static NAPA_NOINLINE void measure_compact_cells(const image_view *im, compact_cells *m, const compact_step rim[4],
                                                double exterior, double threshold, const vec2 measured[4]) {
    const compact_frame *frame = &m->frame;
    m->cells = 1;
    compact_aperture col_aperture, row_aperture;
    if (!measure_compact_aperture(rim[0], rim[1], &col_aperture) ||
        !measure_compact_aperture(rim[2], rim[3], &row_aperture))
        return;
    const compact_aperture *cols = &col_aperture, *rows = &row_aperture;
    const int mask = im->invert ? 255 : 0, ink = m->ink;
    const double span = m->paper - ink;
    const double pitch_x = (rim[1].position - rim[0].position) / 8;
    const double pitch_y = (rim[3].position - rim[2].position) / 8;
    /* Solve the column cells of each sensor row, then accumulate the row
     * weights of those six levels for the solve along the other axis. */
    double weighted[6][6] = {{0}};
    for (int j = 0; j < rows->count; j++) {
        const uint8_t *line = im->p + (size_t)(j + rows->first) * im->stride + cols->first;
        double projected[6] = {0};
        for (int i = 0; i < cols->count; i++) {
            const double level = (line[i] ^ mask) - ink - cols->quiet[i] * span;
            for (int k = 0; k < 6; k++) projected[k] += cols->weight[i][k] * level;
        }
        for (int k = 0; k < 6; k++) {
            double solved = -rows->quiet[j] * span;
            for (int n = 0; n < 6; n++) solved += cols->inverse[k][n] * projected[n];
            for (int n = 0; n < 6; n++) weighted[n][k] += rows->weight[j][n] * solved;
        }
    }
    const int vertical = frame->order >> 1 & 1, reverse_x = frame->order >> 2 & 1, reverse_y = frame->order >> 3 & 1;
    /* The inverse of each axis amplifies independent sensor noise by the
     * square root of its diagonal. */
    double col_gain[6], row_gain[6];
    for (int k = 0; k < 6; k++) {
        col_gain[k] = 1 / sqrt(cols->inverse[k][k]);
        row_gain[k] = 1 / sqrt(rows->inverse[k][k]);
    }
    const double per_span = 1 / span;
    double deviation = 0;
    for (int r = 1; r < 7; r++)
        for (int c = 1; c < 7; c++) {
            int ix = vertical ? r : c, iy = vertical ? c : r;
            if (reverse_x) ix = 7 - ix;
            if (reverse_y) iy = 7 - iy;
            double level = 0;
            for (int n = 0; n < 6; n++) level += rows->inverse[iy - 1][n] * weighted[n][ix - 1];
            /* Bound the high-frequency correction by the inverse filter's
             * noise gain, using the local interpolant as the reference. */
            const double gain = col_gain[ix - 1] * row_gain[iy - 1];
            if (gain < 1) {
                const vec2 p = {rim[0].position + (ix + .5) * pitch_x, rim[2].position + (iy + .5) * pitch_y};
                const double local = sample_tiny_cell(im, p, frame->sharpening / 100.0) - ink;
                level = local + (level - local) * gain;
            }
            const float above = (float)(level - .5 * span);
            m->measured[6 * (r - 1) + c - 1] = above;
            const double fraction = above * per_span + .5;
            deviation += fabs(fraction - (fraction > .5));
        }
    /* A two-level print leaves each cell at ink or at paper. Allow the
     * caller's contrast floor, its bound on a level's noise, at each of the
     * two levels. A narrow quiet strip may also attenuate the estimate of
     * paper. */
    if (deviation / 36 > 2 * frame->contrast / span + fmax(0, 1 - exterior)) return;
    m->cells = 2;
    vec2 corner[4];
    compact_rim_corners(m, corner);
    aligned_mixture mixture;
    if (!aligned_mixture_samples(im, corner, ink, m->paper, frame->contrast, &mixture)) return;
    m->upper_midpoint = mixture.upper_midpoint;
    m->mixture = 1;
    if (aligned_mixture_refused(m->upper_midpoint, threshold, measured)) return;
    refine_compact_cells(&mixture, m->measured, m->refined);
    m->mixture = 2;
}

/* Whether every corner of the quad lies within half a pixel of the measured
 * rim: both then round to the same native pixels. */
static int on_compact_rim(const compact_cells *m, const vec2 q[4]) {
    vec2 corner[4];
    compact_rim_corners(m, corner);
    for (int i = 0; i < 4; i++)
        if (fabs(q[i].x - corner[i].x) > .5 || fabs(q[i].y - corner[i].y) > .5) return 0;
    return 1;
}

/* Read integrated native cells before the dictionary lookup. Only sample
 * coordinates use the measured rim. The caller retains its fitted quad for
 * refinement and for the reported corners. An earlier measurement of the
 * same print is reused: one that selected the same native pixels, or whose
 * rim the final quad lies on in the same reading order. `early` is read only. */
static NAPA_NOINLINE int read_integrated_cells(const image_view *im, const vec2 q[4], double grid[64],
                                               double threshold, int contrast, int sharpening, int rough,
                                               int cells, const compact_cells *early, compact_cells *measurement) {
    compact_frame frame;
    if (!select_compact_frame(im, q, contrast, sharpening, &frame)) return 0;
    compact_cells local;
    compact_cells *fresh = measurement != NULL ? measurement : &local;
    const compact_cells *m = early;
    compact_step rim[4];
    double exterior = 0;
    const int reused = early != NULL && early->rim && (early->cells || !cells) &&
                       memcmp(&early->frame, &frame, offsetof(compact_frame, centre)) == 0 &&
                       (memcmp(&early->frame, &frame, sizeof frame) == 0 || (!rough && on_compact_rim(early, q)));
    if (!reused) {
        measure_compact_edges(im, &frame, fresh, rim, &exterior);
        m = fresh;
    } else if (measurement != NULL) {
        *measurement = *early; /* later reads of nearby quads share it in turn */
    }
    if (m->rim == COMPACT_GRID_FILTERED_RASTER) return COMPACT_GRID_FILTERED_RASTER;
    if (m->rim != COMPACT_GRID_INTEGRATED || !cells) return 0;
    /* Fitted samples read a rim of two native pixels per cell in area. */
    if ((m->edge[1] - m->edge[0]) * (m->edge[3] - m->edge[2]) >= 2 * 64) return 0;
    /* The reported corners remain those of the fitted quad. After
     * refinement, cells measured from the rim describe that quad only
     * where it lies on the rim. */
    if (!rough && !on_compact_rim(m, q)) return 0;
    vec2 corner[4];
    compact_rim_corners(m, corner);
    if (!reused) measure_compact_cells(im, fresh, rim, exterior, threshold, q);
    if (m->cells != 2) return 0;
    const float *above = m->measured;
    float refined[36];
    if (m->mixture && !aligned_mixture_refused(m->upper_midpoint, threshold, q)) {
        above = m->refined;
        if (m->mixture != 2) {
            /* The preliminary threshold did not admit the shared mixtures. */
            aligned_mixture mixture;
            if (aligned_mixture_samples(im, corner, m->ink, m->paper, contrast, &mixture)) {
                refine_compact_cells(&mixture, m->measured, refined);
                above = refined;
            } else {
                above = m->measured;
            }
        }
    }
    for (int k = 0; k < 36; k++) grid[8 * (k / 6) + k % 6 + 9] = threshold + above[k];
    return COMPACT_GRID_INTEGRATED;
}

/* For a pixel-aligned, two-level raster, adjacent pixel rows and columns
 * change only at cell boundaries. Find integer cell centres consistent with
 * every observed transition. If two compatible raster phases place a centre
 * on different sides of a transition, the samples are ambiguous. */
static int raster_centres(int size, uint32_t changes, int centres[8]) {
    int found = 0;
    for (int phase = 0; phase < 8; phase++) {
        int edge[9];
        uint32_t allowed = 0;
        for (int k = 0; k <= 8; k++) {
            edge[k] = (k * size + phase) / 8;
            allowed |= 1u << edge[k];
        }
        if (changes & ~allowed) continue;
        for (int k = 0; k < 8; k++) {
            int x = (edge[k] + edge[k + 1] - 1) / 2;
            if (found) {
                uint32_t before = (1u << (centres[k] + 1)) - 1;
                uint32_t after = (1u << (x + 1)) - 1;
                if (changes & (before ^ after)) return 0;
            }
            centres[k] = x;
        }
        found = 1;
    }
    return found;
}

static NAPA_NOINLINE int read_compact_raster(const image_view *im, const vec2 q[4], double grid[64],
                                             double threshold, vec2 bounds[4], int contrast) {
    int x0 = im->w, y0 = im->h, x1 = -1, y1 = -1;
    for (int i = 0; i < 4; i++) {
        vec2 a = q[i], b = q[(i + 1) & 3];
        if (!(a.x >= 0 && a.x < im->w && a.y >= 0 && a.y < im->h) ||
            fmin(fabs(a.x - b.x), fabs(a.y - b.y)) >= 1) return 0;
        if (fabs(a.x - b.x) < fabs(a.y - b.y)) {
            int edge = (int)ceil(.5 * (a.x + b.x));
            if (b.y > a.y) x1 = edge - 1;
            else x0 = edge;
        } else {
            int edge = (int)ceil(.5 * (a.y + b.y));
            if (b.x > a.x) y0 = edge;
            else y1 = edge - 1;
        }
    }
    int w = x1 - x0 + 1, h = y1 - y0 + 1;
    if (w < 8 || h < 8 || w > 24 || h > 24 || x0 < 1 || y0 < 1 || x1 >= im->w - 1 || y1 >= im->h - 1) return 0;
    uint32_t rows[24], columns_changed = 0, rows_changed = 0;
    const uint8_t *p = im->p + (size_t)y0 * im->stride + x0;
    const int mask = im->invert ? 255 : 0;
    int ink_min = 255, ink_max = 0, paper_min = 256, paper_max = 0;
    int quiet_min = 255;
    const int cutoff = (int)threshold;
    for (int y = 0; y < h; y++, p += im->stride) {
        if ((p[0] ^ mask) > cutoff || (p[w - 1] ^ mask) > cutoff) return 0;
        int left = p[-1] ^ mask, right = p[w] ^ mask;
        if (left < quiet_min) quiet_min = left;
        if (right < quiet_min) quiet_min = right;
        if (quiet_min - (p[0] ^ mask) < contrast) return 0;
        uint32_t row = 0;
        for (int x = 0; x < w; x++) {
            int v = p[x] ^ mask;
            if (v <= cutoff) {
                if (v < ink_min) ink_min = v;
                if (v > ink_max) ink_max = v;
            } else {
                if (v < paper_min) paper_min = v;
                if (v > paper_max) paper_max = v;
                row |= 1u << x;
            }
        }
        rows[y] = row;
        if (y && row != rows[y - 1]) rows_changed |= 1u << y;
        columns_changed |= row ^ (row << 1);
    }
    if (rows[0] || rows[h - 1] || paper_min > 255 || quiet_min - ink_max < contrast) return 0;
    const int ink_spread = ink_max - ink_min, paper_spread = paper_max - paper_min;
    const int gap = paper_min - ink_max;
    const int flat = ink_spread <= contrast && paper_spread <= contrast && gap > ink_spread + paper_spread;
    /* Filtering can broaden both levels while preserving all transitions. Require the
     * native ink/paper midpoint and the rim threshold to fall in the same empty gap.
     * The gap must exceed the contrast floor and the radius of each observed class. */
    const int twice_midpoint = ink_min + paper_max;
    if (!flat && (twice_midpoint <= 2 * ink_max || twice_midpoint >= 2 * paper_min ||
                  gap <= contrast || 2 * gap <= ink_spread || 2 * gap <= paper_spread)) return 0;
    const uint8_t *top = im->p + (size_t)(y0 - 1) * im->stride + x0;
    const uint8_t *bottom = im->p + (size_t)(y1 + 1) * im->stride + x0;
    for (int x = 0; x < w; x++)
        if ((top[x] ^ mask) - ink_max < contrast || (bottom[x] ^ mask) - ink_max < contrast) return 0;
    for (int i = 0; i < 4; i++) {
        bounds[i].x = q[i].x < 0.5 * (x0 + x1) ? x0 - 0.5 : x1 + 0.5;
        bounds[i].y = q[i].y < 0.5 * (y0 + y1) ? y0 - 0.5 : y1 + 0.5;
    }
    int xs[8], ys[8];
    if (!raster_centres(w, columns_changed, xs) || !raster_centres(h, rows_changed, ys)) return 0;
    int vertical = fabs(q[1].y - q[0].y) > fabs(q[1].x - q[0].x);
    for (int r = 1; r < 7; r++) for (int c = 1; c < 7; c++) {
        int x = vertical ? r : c, y = vertical ? c : r;
        if ((vertical ? q[3].x : q[1].x) < q[0].x) x = 7 - x;
        if ((vertical ? q[1].y : q[3].y) < q[0].y) y = 7 - y;
        grid[8 * r + c] = im->p[(size_t)(y0 + ys[y]) * im->stride + x0 + xs[x]] ^ mask;
    }
    /* With a whole number of native pixels per cell, every pixel has one
     * dominant cell. Other broadened rasters still need a mixing model. */
    return flat ? COMPACT_GRID_RASTER : w % 8 == 0 && h % 8 == 0 ? COMPACT_GRID_FILTERED_RASTER
                                                                   : COMPACT_GRID_UNVERIFIED_RASTER;
}

/* A clipped quiet ring contains replicated pixels. Use visible ink and paper medians
 * and measure high-frequency noise locally: the mixed second-difference kernel
 * cancels a linear ramp and has L2 norm six. Subtract its amplified median magnitude
 * before applying the normal minimum contrast. */
static NAPA_NOINLINE double visible_rim_contrast(const image_view *im, const double H[9], const double border[28],
                                                 const double ring[36], double amplification) {
    double ink[28], paper[36], noise[64], scratch[64];
    int ni = 0, nw = 0, nn = 0;
    for (int i = 0; i < 64; i++) {
        vec2 pt = project(H, grid8_border_u[i], grid8_border_v[i]);
        if (!inside_frame(im, pt)) continue;
        if (i < 28)
            ink[ni++] = border[i];
        else
            paper[nw++] = ring[i - 28];
        int x = (int)(pt.x + .5), y = (int)(pt.y + .5);
        ptrdiff_t s = im->stride;
        const uint8_t *row = im->p + (size_t)y * s + x;
        noise[nn++] = fabs((double)(4 * row[0] - 2 * (row[-1] + row[1] + row[s] + row[-s]) + row[s + 1] +
                                    row[s - 1] + row[1 - s] + row[-s - 1])) /
                      6;
    }
    if (ni < 3 || nw < 3) return 0;
    return select_kth(paper, nw, nw / 2, scratch) - select_kth(ink, ni, ni / 2, scratch) -
           amplification * select_kth(noise, nn, nn / 2, scratch);
}

typedef enum {
    SAMPLE_CALLER_LIMIT,
    SAMPLE_PROVISIONAL_REPAIR,
    SAMPLE_INTERNAL_ROUGH,
    SAMPLE_CENTRED
} sampled_allowance;

/* Two adjacent light cells on any side interrupt the rough black outline. An
 * isolated light sample can be a corner or a local reflection; a gap leaves
 * an over-budget whole too uncertain to displace independently fitted pieces. */
static int border_has_gap(const family_layout *L, const double *grid, double threshold) {
    const int width = L->width, stride = L->grid;
    const int starts[4] = {0, (width - 1) * stride, 0, width - 1};
    const int steps[4] = {1, 1, stride, stride};
    grid += L->outer * (stride + 1);
    for (int side = 0; side < 4; side++) {
        const double *p = grid + starts[side];
        int light = p[0] >= threshold;
        for (int i = 1; i < width; i++) {
            int next = p[i * steps[side]] >= threshold;
            if (light && next) return 1;
            light = next;
        }
    }
    return 0;
}

static NAPA_NOINLINE void sample_inner_cells(const image_view *im, const double H[9], int W, int G, int o,
                                             const double *center, double *grid) {
    double u[256], v[256], val[256];
    int at[256], n = 0;
    for (int r = 1 - o; r < W - 1 + o; r++) {
        for (int c = 1 - o; c < W - 1 + o; c++) {
            if (o > 0 && r >= 0 && r < W && c >= 0 && c < W && (r == 0 || r == W - 1 || c == 0 || c == W - 1))
                continue; /* a border cell, already read */
            u[n] = center[c], v[n] = center[r], at[n++] = (r + o) * G + c + o;
        }
    }
    if (n <= 0) return; /* unreachable for valid families; proves u/v are initialized */
    sample_points(im, H, u, v, n, val);
    for (int k = 0; k < n; k++) grid[at[k]] = val[k];
}

/* On a weak preliminary match, the final samples must establish their own
 * contrast. A split piece whose first fit resolves individual cells also
 * retains that sampling grid across subpixel refinements of its side length. */
typedef enum {
    SAMPLE_NORMAL, SAMPLE_EXACT_SEED, SAMPLE_SUPPORTED_SEED, SAMPLE_PROVISIONAL_SEED, SAMPLE_WEAK, SAMPLE_WEAK_RESOLVED
} sample_support;

static uint64_t sampled_word(const family_layout *L, const double *grid, double threshold) {
    uint64_t word = 0;
    for (int k = 0; k < L->nbits; k++) word = (word << 1) | (grid[L->cell[k]] > threshold ? 1u : 0u);
    return word;
}

/* A provisional seed retains its measured bits. Trust independent fitted
 * samples if they preserve reliable cells and resolve enough preliminary
 * errors to satisfy the caller's budget. */
static NAPA_NOINLINE int supports_refined_samples(const image_view *im, const double H[9], const family_layout *L,
                                                  const double *center, double grid[64], int calibrated,
                                                  double threshold, double gain, uint64_t provisional,
                                                  const edge_levels *early, int budget) {
    double linear[64];
    const double *src = grid;
    if (!calibrated) {
        memcpy(linear, grid, sizeof linear);
        for (int r = 1; r < 7; r++)
            for (int c = 1; c < 7; c++)
                linear[8 * r + c] = sample_bilinear(im, project(H, center[c], center[r]).x,
                                                    project(H, center[c], center[r]).y);
        src = linear;
    }
    uint64_t sharpened = 0;
    for (int k = 0; k < 36; k++) {
        const int i = L->cell[k];
        double lap = 4 * src[i];
        lap -= src[i - 8];
        lap -= src[i + 8];
        lap -= src[i - 1];
        lap -= src[i + 1];
        sharpened = (sharpened << 1) | (src[i] + gain * lap > threshold);
    }
    const uint64_t errors = early->provisional_errors, changed = sharpened ^ provisional;
    const uint64_t remaining = errors ^ changed;
    const int distance = napa_popcount64(remaining);
    int ok = (!(changed & ~(errors | early->uncertain_cells)) &&
              distance <= budget && (distance < 3 || errors_connected(L, remaining))) ||
             (sampled_word(L, src, threshold) ^ provisional) == errors;
    if (ok && !calibrated) memcpy(grid, linear, sizeof linear);
    return ok;
}

/* Whether the corrected cells are among the least certain samples. A
 * read with a misplaced grid tends to disagree even on cells whose values
 * lie far from the threshold. Compare ranks so the test follows contrast. */
static int corrections_uncertain(const family_layout *L, const double *grid, double threshold,
                                 uint64_t wrong, int denominator) {
    double strongest_error = 0.0;
    for (int k = 0; k < L->nbits; k++) {
        if (wrong >> (L->nbits - 1 - k) & 1)
            strongest_error = fmax(strongest_error, fabs(grid[L->cell[k]] - threshold));
    }
    int agreeing = 0, clearer = 0;
    for (int k = 0; k < L->nbits; k++) {
        if (wrong >> (L->nbits - 1 - k) & 1) continue;
        agreeing++;
        clearer += fabs(grid[L->cell[k]] - threshold) > strongest_error;
    }
    return clearer * denominator >= agreeing * (denominator - 1);
}

/* Decode the tag inside quad q (reordered in place to a consistent winding). `slack` loosens the
 * border and Hamming limits, for a cheap early decode on unrefined corners. Optionally reports each
 * side's border level (side_level), the tag's black and white levels, and its matched code in q's
 * observed orientation (code_out). A provisional read outside the correction
 * budget supplies its measured bits as the calibration labels. */
static int decode_sampled_quad(napa_detector *det, const image_view *im, vec2 q[4],
                               const napa_params *params, int slack, napa_detection *out, double side_level[4],
                               edge_levels *levels, uint64_t *code_out, const uint64_t *prior,
                               const edge_levels *early_samples, sample_support support, sampled_allowance allowance,
                               const compact_cells *compact) {
    const family_layout *L = &det->fam;
    const int W = L->width, o = L->outer, G = L->grid;
    int weak = support == SAMPLE_WEAK || support == SAMPLE_WEAK_RESOLVED;
    if (levels != NULL) {
        levels->compact_grid = 0, levels->final_raster = 0, levels->supported_word = 0;
        levels->sampled_word = 0;
        levels->stable_cells = 0;
        levels->uncertain_cells = levels->provisional_errors = 0;
        levels->compact.rim = 0;
    }
    if (signed_area(q) < 0) {
        vec2 t = q[1];
        q[1] = q[3];
        q[3] = t;
    }
    const double *center = L->cell_center + o + 1;
    double H[9];
    vec2 sample_quad[4];
    int oblique = 0, independent = 0, measured_oblique = 0;
    int tiny = params->min_tag_px < 16 && W == 8 && G == 8 && tiny_sampling_quad(q, sample_quad, &oblique, slack, 1);
    /* The compact tools read native sensor pixels through the plain
     * homography and model blur in linear light. They belong to the first
     * pass (no probe or recovery) over a tag the lens leaves straight; with
     * a camera gamma only the linearized copy qualifies. */
    const int linear_light = !det->has_camera_gamma || im->p == det->linear_frame;
    /* Compact cell reconstruction models linear optical mixing; gamma-encoded
     * views (preliminary rough decode and raw fallback) keep ordinary sampling. */
    if (!linear_light) tiny = oblique = 0;
    const int bent = tiny && lens_bends(im, q);
    const int native_pixels = L->nbits == 36 && !det->grid_probe && !det->recovery_support && !bent && linear_light;
    const int native_compact = tiny && !oblique;
    if (oblique) {
        vec2 measured[4];
        measured_oblique = measured_tiny_rim(im, q, measured, 0);
        if (measured_oblique) memcpy(sample_quad, measured, sizeof sample_quad);
    } else if (tiny) {
        /* A side crossing sensor rows and columns supplies independent ink
         * coverage measurements. When all four do, centre the sampling grid
         * between that rim and the fitted quad. Sides within one native row
         * or column share pixel phase and keep their existing alignment. */
        independent = 1;
        for (int k = 0; k < 4; k++) {
            vec2 a = q[k], b = q[(k + 1) & 3];
            if (fmin(fabs(a.x - b.x), fabs(a.y - b.y)) < 1) independent = 0;
        }
        vec2 measured[4];
        if (independent && measured_tiny_rim(im, q, measured, 1)) {
            for (int k = 0; k < 4; k++) {
                sample_quad[k].x += 0.5 * (measured[k].x - sample_quad[k].x);
                sample_quad[k].y += 0.5 * (measured[k].y - sample_quad[k].y);
            }
        }
    }
    /* Measure ink and paper on the fitted rim where resolved cells or
     * independent sensor crossings support it. Keep the adjusted grid for
     * a narrow unresolved rim whose sides share the same pixel phase. */
    const int unresolved_area = tiny && signed_area(q) < W * W * 2 && support != SAMPLE_WEAK_RESOLVED;
    square_to_quad(tiny && !independent && (oblique || unresolved_area) ? sample_quad : q, H);
    double grid[256];
    double border[64];
    double black, white;
    /* Border cells and the quiet-zone ring first: most candidates are rejected on their contrast
     * or border before the payload cells are worth sampling. */
    double ring[68];
    int dark = read_border(L, im, H, params->min_contrast, grid, border, &black, &white, tiny ? ring : NULL);
    if (dark < 0) return 0;
    if (tiny) {
        /* Pixel sharpening amplifies noise along both image axes. Reserve
         * that read for separated ink and paper levels after accounting for
         * the dispersion actually observed on the border and quiet ring. */
        double dispersion = 0;
        for (int i = 0; i < 28; i++) dispersion += fabs(border[i] - black) / 28;
        for (int i = 0; i < 36; i++) dispersion += fabs(ring[i] - white) / 36;
        const double amplification = 1 + 4 * (params->sharpening_x100 / 100.0);
        if (white - black - dispersion < params->min_contrast * amplification * amplification) {
            int partial = 0;
            if (oblique)
                for (int k = 0; k < 4; k++) partial |= !inside_frame(im, q[k]);
            if (!partial || visible_rim_contrast(im, H, border, ring, amplification * amplification) < params->min_contrast) {
                tiny = oblique = 0;
                square_to_quad(q, H);
                if (((weak && measured_oblique && white - black - dispersion >= params->min_contrast) ||
                     (native_compact && !independent && unresolved_area)) && memcmp(sample_quad, q, sizeof sample_quad) != 0) {
                    /* The fitted payload and its border threshold must use the same grid. */
                    dark = read_border(L, im, H, params->min_contrast, grid, border, &black, &white, NULL);
                    if (dark < 0) return 0;
                }
            }
        }
    }
    /* Keep provisional calibration only if the refined border also closes. */
    if (support == SAMPLE_PROVISIONAL_SEED && dark != 4 * (W - 1)) weak = 1;
    /* Resolved cells keep the fitted grid that read their border. A quad
     * whose sides could each lie half a pixel outside an unresolved rim at
     * both ends keeps the phase-adjusted grid close to a sensor axis, as
     * does any read through a bending lens or of gamma-encoded light. */
    const double resolved_side = sqrt(2.0 * W * W) + 1;
    const int resolved = native_pixels && signed_area(q) >= resolved_side * resolved_side;
    if (tiny && ((independent && unresolved_area) || (!oblique && !unresolved_area && !independent && !resolved)))
        square_to_quad(sample_quad, H);
    if (levels != NULL) {
        levels->black = black; levels->white = white; levels->has_model = 0; levels->model_pending = 0;
        levels->all_border_dark = dark == 4 * (W - 1);
        levels->weak_small_border = params->min_tag_px < 16 && W == 8 && !levels->all_border_dark;
    }
    double thr = 0.5 * (black + white);
    if (dark < min_border(L, params->min_border_cells) - slack) return 0;
    /* Every other cell of the grid: the payload, and for families with data outside the quiet ring,
     * that ring and the data around it. */
    /* Without an exact raster, compact sampling needs help below two native pixels
     * per cell in area. Oblique cells can still be narrow along one axis. */
    const int unresolved = tiny && (oblique || unresolved_area);
    vec2 raster_bounds[4];
    int raster = 0;
    if (tiny && !oblique && L->nbits == 36 && !det->grid_probe && !det->recovery_support)
        raster = read_compact_raster(im, sample_quad, grid, thr, raster_bounds, params->min_contrast);
    const int measured_rim = raster != COMPACT_GRID_RASTER && native_compact && native_pixels;
    /* One rim measurement decides the payload samples before any dictionary
     * lookup. Between whole pixel pitches, integer cell centres hold only if
     * a common translation of two levels explains the native pixels. Below
     * two native pixels per cell in area, where fitted sampling needs a
     * reconstruction, other measured rims supply integrated native cells.
     * The rim decides that area: measure it unless the quad is resolved
     * with half a pixel to spare on every side. */
    const int integrate = measured_rim && allowance != SAMPLE_CENTRED && !resolved;
    const int optical = measured_rim && (raster == COMPACT_GRID_UNVERIFIED_RASTER || integrate)
        ? read_integrated_cells(im, q, grid, thr, params->min_contrast, params->sharpening_x100, slack,
                                integrate, compact, levels ? &levels->compact : NULL) : 0;
    if (raster == COMPACT_GRID_UNVERIFIED_RASTER)
        raster = optical == COMPACT_GRID_FILTERED_RASTER ? COMPACT_GRID_FILTERED_RASTER : 0;
    if (optical == COMPACT_GRID_INTEGRATED) raster = COMPACT_GRID_INTEGRATED;
    const int calibrated = !raster && !weak && unresolved && !oblique && L->nbits == 36 && prior != NULL &&
                           det->recovery_support == NULL;
    const int provisional = unresolved && !oblique && !raster && !slack && prior && early_samples &&
                            early_samples->provisional_errors && L->nbits == 36 && !det->recovery_support;
    if (unresolved && !calibrated && !raster) {
        double gain = params->sharpening_x100 / 100.0;
        for (int r = 1; r < 7; r++)
            for (int c = 1; c < 7; c++)
                grid[8 * r + c] = sample_tiny_cell(im, project(H, center[c], center[r]), gain);
    } else if (!raster) {
#ifdef NAPA_LINUX_AARCH64
        if (W == 8 && G == 8 && L->cells == 8.0) {
            double val[36];
            sample_points(im, H, grid8_payload_u, grid8_payload_v, 36, val);
            for (int k = 0; k < 36; k++) grid[grid8_payload_index[k]] = val[k];
        } else
#endif
            sample_inner_cells(im, H, W, G, o, center, grid);
    }
    if (o > 0) {
        /* The grid's outermost ring, outside the quiet ring. */
        for (int r = -o; r < W + o; r++) {
            for (int c = -o; c < W + o; c += (r == -o || r == W + o - 1) ? 1 : W + 2 * o - 1) {
                vec2 p = project(H, center[c], center[r]);
                grid[(r + o) * G + c + o] = sample_bilinear(im, p.x, p.y);
            }
        }
    }
    if (side_level != NULL) border_side_levels(L, grid, black, white, side_level);
    if (det->soft_capturing) {
        /* Soft scoring uses sampled intensities even when the ordinary word
         * came directly from a measured digital raster. */
        double sampled[64];
        const double *soft_grid = grid;
        double soft_black = black, soft_white = white;
        if (unresolved && !raster) {
            /* Soft scoring needs sensor samples, without the compact grid's reconstruction. */
            double plain_h[9], plain_border[64];
            square_to_quad(q, plain_h);
            const int plain_dark = read_border(L, im, plain_h, params->min_contrast, sampled, plain_border,
                                               &soft_black, &soft_white, NULL);
            if (plain_dark >= 0 && plain_dark >= min_border(L, params->min_border_cells) - slack) {
                sample_inner_cells(im, plain_h, W, G, o, center, sampled);
                soft_grid = sampled;
            } else {
                soft_black = black, soft_white = white;
            }
        } else if (raster) {
            memcpy(sampled, grid, sizeof sampled);
            sample_inner_cells(im, H, W, G, o, center, sampled);
            soft_grid = sampled;
        }
        soft_capture(det, q, soft_black, soft_white, soft_grid);
        blocked_capture(det, q, black, white, raster ? soft_grid : grid);
    }
    if (det->grid_probe != NULL) {
        soft_candidate *e = det->grid_probe;
        for (int k = 0; k < 4; k++) e->quad[2 * k] = (float)q[k].x, e->quad[2 * k + 1] = (float)q[k].y;
        e->black = (float)black, e->white = (float)white, e->order = 1;
        for (int k = 0; k < 64; k++) e->grid[k] = (float)grid[k];
    }
    const int supported_direct = provisional &&
        supports_refined_samples(im, H, L, center, grid, calibrated, thr, params->sharpening_x100 / 100.0,
                                 *prior, early_samples, params->max_hamming);
    double binary_threshold = -1;
    if (unresolved && !calibrated && !raster && !supported_direct) {
        int confirm = weak && !oblique && L->nbits == 36 && det->recovery_support == NULL;
        unmix_tiny_payload(im, H, grid, !oblique, black, white, L, prior, confirm ? &binary_threshold : NULL);
    }
    /* Sharpen the cell samples, as upstream AprilTag does, to undo blur between neighbouring cells. */
    double unsharpened[256];
    const int guarded = det->recovery_support != NULL;
    memcpy(unsharpened, grid, sizeof(double) * (size_t)(G * G));
    if (!raster && params->sharpening_x100 > 0 && binary_threshold < 0) {
        double k = params->sharpening_x100 / 100.0;
#ifdef NAPA_LINUX_AARCH64
        if (W == 8 && G == 8) {
            /* Both 36-bit families keep the entire payload inside the border. */
            for (int r = 1; r < 7; r++)
                for (int c = 1; c < 7; c++) {
                    const int i = r * 8 + c;
                    const double v = unsharpened[i];
                    double lap = 4 * v;
                    lap -= unsharpened[i - 8];
                    lap -= unsharpened[i + 8];
                    lap -= unsharpened[i - 1];
                    lap -= unsharpened[i + 1];
                    grid[i] = v + k * lap;
                }
        } else
#endif
        for (int r = 0; r < G; r++) {
            for (int c = 0; c < G; c++) {
                double v = unsharpened[r * G + c], lap = 4 * v;
                lap -= r > 0 ? unsharpened[(r - 1) * G + c] : v;
                lap -= r < G - 1 ? unsharpened[(r + 1) * G + c] : v;
                lap -= c > 0 ? unsharpened[r * G + c - 1] : v;
                lap -= c < G - 1 ? unsharpened[r * G + c + 1] : v;
                grid[r * G + c] = v + k * lap;
            }
        }
    }

    /* Both fits measured the same exact word. Keep the independently read
     * refined cells at the rim threshold when they confirm the first fit. */
    const int confirmed_direct = supported_direct || (calibrated && support == SAMPLE_EXACT_SEED &&
        sampled_word(L, grid, thr) == *prior);
    if (calibrated && !confirmed_direct) {
        /* A cell supported by one dominant sensor pixel supplies an
         * independent level where its preliminary label was uncertain. */
        double direct[36], weight[36];
        uint64_t uncertain = 0;
        uint64_t inspect = early_samples && !bent ? early_samples->uncertain_cells : 0;
        while (inspect) {
            const int bit = napa_ctz64(inspect);
            inspect &= inspect - 1;
            const int k = 35 - bit, cell = L->cell[k];
            const vec2 p = project(H, center[cell & 7], center[cell >> 3]);
            if (!sample_is_observed(im, p.x, p.y)) continue;
            const int x = (int)(p.x + 0.5), y = (int)(p.y + 0.5);
            const double tap = (1 - fabs(x - p.x)) * (1 - fabs(y - p.y));
            if (tap < 0.5) continue;
            uncertain |= UINT64_C(1) << bit;
            direct[k] = grid[cell] - thr;
            weight[k] = fmax(0, 3 * tap - 2);
        }
        thr = compact_threshold(L, *prior, uncertain, unsharpened, grid, black, white, params->min_contrast);
        while (uncertain) {
            const int k = 35 - napa_ctz64(uncertain), cell = L->cell[k];
            uncertain &= uncertain - 1;
            grid[cell] += weight[k] * (direct[k] - (grid[cell] - thr));
        }
    } else if (binary_threshold >= 0)
        thr = binary_threshold;
    else if (unresolved && !raster && !confirmed_direct)
        thr = payload_midpoint(L, grid, thr, !oblique);
    int aligned = !raster && slack && unresolved && !oblique && L->nbits == 36 &&
                  aligned_payload(im, sample_quad, q, grid, thr, black, white, params->min_contrast);
    uint64_t code = sampled_word(L, grid, thr);
    int max_hamming = params->max_hamming < L->max_hamming ? params->max_hamming : L->max_hamming;
    int soft = L->soft_hamming > max_hamming ? L->soft_hamming : max_hamming;
    /* Internally exact-only candidates retain the ordinary caller's rough
     * allowance. Their measured word must still pass the internal bit limit. */
    if (allowance == SAMPLE_INTERNAL_ROUGH && params->min_tag_px >= 16 && soft < L->recommended_hamming &&
        signed_area(q) >= 4.0 * W * W)
        soft = L->recommended_hamming;
    /* The raster proves a complete dark border and a unique word. Apply
     * final correction rules now. An internally exact undersized proposal
     * may carry a one-bit read to the caller's small-tag policy check. */
    const int final_raster = raster == COMPACT_GRID_RASTER && !bent && !det->has_camera_gamma;
    if (final_raster) {
        if (slack && allowance == SAMPLE_INTERNAL_ROUGH && max_hamming == 0) max_hamming = 1;
        slack = 0;
        soft = max_hamming;
    }
    /* Preliminary words stand in for noisy geometry. The final read
     * enforces the caller's bit budget after refinement, at any tag size:
     * a closed border earns the family's recommended allowance here. */
    const double *border_grid = unsharpened;
    const int closed_rough = slack && W == 8 && G == 8 && allowance == SAMPLE_CALLER_LIMIT &&
        (dark == 4 * (W - 1) || (dark >= 3 * W && !border_has_gap(L, border_grid, 0.5 * (black + white))));
    const int rough_limit = closed_rough ? L->recommended_hamming : soft;
    const int limit = (slack ? (rough_limit > soft ? rough_limit : soft) : max_hamming) + slack;
    const int repair = allowance == SAMPLE_PROVISIONAL_REPAIR && !guarded && L->recommended_hamming > max_hamming;
    int hard_distance = 64;
    int hard = nearest_code(det, code, repair ? L->recommended_hamming + slack : limit, &hard_distance);
    if (levels != NULL) {
        levels->compact_grid = raster ? raster : aligned ? COMPACT_GRID_SHARED : 0;
        levels->final_raster = final_raster;
    }
    int best = hard_distance;
    int bi = best <= limit ? hard : -1;
    if (bi < 0 && !raster && slack == 0 && params->sharpening_x100 > 0 && L->piece_hamming >= 0) {
        /* Sharpening can flip a cell that read correctly before it. Only an exact code counts here: a corrected one
         * would raise the chance of a false match for a very small gain. Families with short codes don't retry. */
        const uint64_t unsharpened_code = sampled_word(L, unsharpened, thr);
        int unsharpened_best = 64, match = nearest_code(det, unsharpened_code, 0, &unsharpened_best);
        if (match >= 0) bi = match, best = unsharpened_best, code = unsharpened_code, memcpy(grid, unsharpened, sizeof(double) * (size_t)(G * G));
    }
    if (bi < 0 && slack == 0 && soft > max_hamming) {
        /* Soft decision, for families whose codes are too close for more hard corrections: accept up to
         * `soft` wrong bits only if they are exactly the least certain readings (nearest the threshold),
         * as blur and compression make them. A random pattern's wrong bits are that set by chance only
         * once in C(n, d), so each extra bit adds about the chance-match rate of exact decoding. */
        bi = nearest_code(det, code, soft, &best);
        if (bi >= 0) {
            uint64_t wrong = code ^ L->codes[bi];
            double worst_wrong = 0, best_right = 1e300;
            for (int k = 0; k < L->nbits; k++) {
                double certainty = fabs(grid[L->cell[k]] - thr);
                if (wrong >> (L->nbits - 1 - k) & 1) worst_wrong = certainty > worst_wrong ? certainty : worst_wrong;
                else best_right = certainty < best_right ? certainty : best_right;
            }
            if (worst_wrong >= best_right) bi = -1;
        }
    }
    /* A wider match may guide a border repair only after the ordinary read has had priority. */
    if (bi < 0 && repair && hard >= 0 && (!slack || dark == 4 * (W - 1) ||
        !border_has_gap(L, border_grid, 0.5 * (black + white)))) {
        bi = hard;
        best = hard_distance;
    }
    /* Ignore settings with no match. All settings that match must agree on
     * the code and orientation. Retain the read with the fewest corrections. */
    if (guarded && (bi < 0 || best > 0)) {
        if (dark < 26 || !recovery_supported(det, q)) return 0;
        const double gains[] = {.15,.40}, fractions[] = {.46,.34};
        int agreed = -1, agreed_bits = 3;
        for (int a = 0; a < 2; a++) {
            double values[64];
            for (int r = 0; r < 8; r++) for (int c = 0; c < 8; c++) {
                double x = unsharpened[r*8+c], lap = 4*x;
                lap -= r > 0 ? unsharpened[(r-1)*8+c] : x;
                lap -= r < 7 ? unsharpened[(r+1)*8+c] : x;
                lap -= c > 0 ? unsharpened[r*8+c-1] : x;
                lap -= c < 7 ? unsharpened[r*8+c+1] : x;
                values[r*8+c] = x + gains[a]*lap;
            }
            for (int b = 0; b < 2; b++) {
                double threshold = black + fractions[b]*(white-black);
                uint64_t candidate = 0;
                for (int k = 0; k < L->nbits; k++)
                    candidate = (candidate << 1) | (values[L->cell[k]] > threshold);
                int errors;
                int index = nearest_code(det, candidate, 2, &errors);
                if (index < 0) continue;
                if (agreed >= 0 && index != agreed) return 0;
                agreed = index;
                if (errors < agreed_bits) {
                    agreed_bits = errors;
                    code = candidate;
                    thr = threshold;
                    memcpy(grid, values, sizeof values);
                }
            }
        }
        bi = agreed, best = agreed_bits;
    }
    if (bi < 0) return 0;
    /* Require more evidence for multiple corrections on estimated cells
     * or centred sides. An earlier independent read of the same word with
     * its own support also supplies that evidence. */
    const int corroborated = support == SAMPLE_EXACT_SEED ||
        (support == SAMPLE_SUPPORTED_SEED && allowance != SAMPLE_CENTRED);
    if (slack == 0 && L->nbits == 36 && best > 1 &&
        (raster == COMPACT_GRID_INTEGRATED || (!raster && (unresolved || allowance == SAMPLE_CENTRED))) &&
        !(corroborated && prior != NULL && *prior == L->codes[bi]) &&
        !corrections_uncertain(L, grid, thr, code ^ L->codes[bi], allowance == SAMPLE_CENTRED ? 3 : 2)) {
        /* The sign of a clearly damaged cell must agree on both complete
         * rims. Blur can change other cells when the grid moves. */
        const uint64_t wrong = code ^ L->codes[bi];
        if (raster || early_samples == NULL || prior == NULL || dark != 4 * (W - 1) ||
            napa_popcount64(*prior ^ L->codes[bi]) > L->recommended_hamming ||
            (wrong & (~early_samples->stable_cells | (early_samples->sampled_word ^ code))))
            return 0;
        const uint64_t unsharpened_word = sampled_word(L, unsharpened, 0.5 * (black + white));
        /* Calibration must preserve other errors measured on both grids. */
        const uint64_t stable_errors = early_samples->stable_cells &
            ~(early_samples->sampled_word ^ unsharpened_word) & (unsharpened_word ^ L->codes[bi]);
        if (stable_errors & ~wrong) return 0;
        const uint64_t unsupported = wrong & (unsharpened_word ^ code);
        /* One of two corrections can cross the threshold on the refined
         * grid if the whole word was stable before refinement. */
        if (unsupported && !(best == 2 && early_samples->sampled_word == code &&
                             early_samples->stable_cells == UINT64_MAX && unsupported != wrong))
            return 0;
    }
    /* Three corrected bits are accepted only when the wrong cells touch (8-connected): real damage,
     * a finger, cable, or glare spot, is spatially coherent, while a random pattern that happens to
     * fall within three bits of a code has its errors scattered: for tag36h11, only 420 of the 7,140
     * three-cell placements are connected, so this rejects ~94% of chance three-bit matches. */
    if (slack == 0 && best == 3 && !errors_connected(L, code ^ L->codes[bi])) return 0;
    if (code_out != NULL) *code_out = slack && best > max_hamming ? code : L->codes[bi];
    int rot = L->rotations[bi];
    /* Observed grid == rot90(canonical, rot); the canonical top-left sits at corner index (4 - rot) % 4. */
    for (int k = 0; k < 4; k++) {
        vec2 c = (raster == COMPACT_GRID_RASTER ? raster_bounds : q)[(k - rot + 4) & 3];
        out->corners[2 * k] = c.x;
        out->corners[2 * k + 1] = c.y;
    }
    out->id = L->ids[bi];
    out->hamming = best;
    /* As upstream AprilTag: the smaller of the white and black payload bits' mean distance from the
     * threshold, in grey levels. Low values mean bits were nearly ambiguous. */
    double white_sum = 0, black_sum = 0;
    int white_n = 0, black_n = 0;
    for (int k = 0; k < L->nbits; k++) {
        double v = grid[L->cell[k]] - thr;
        if (v > 0) white_sum += v, white_n++;
        else black_sum -= v, black_n++;
    }
    double wm = white_n ? white_sum / white_n : 0, bm = black_n ? black_sum / black_n : 0;
    out->decision_margin = (float)(wm < bm ? wm : bm);
    if (levels != NULL && slack) {
        if (best > 0 && L->nbits == 36 && params->min_tag_px < 16) {
            if (best > max_hamming) levels->provisional_errors = code ^ L->codes[bi];
            for (int k = 0; k < 36; k++) {
                int j = L->cell[k];
                double v = grid[j] - thr;
                double before = unsharpened[j] - .5 * (black + white);
                if (v * before < 0 || fabs(v) < .5 * out->decision_margin)
                    levels->uncertain_cells |= UINT64_C(1) << (35 - k);
            }
        }
        levels->supported_word = best == 0 ||
            (L->nbits == 36 && best <= L->recommended_hamming &&
             corrections_uncertain(L, grid, thr, code ^ L->codes[bi], 2));
        if (L->nbits == 36 && best > 1 && best <= L->recommended_hamming && !raster &&
            dark == 4 * (W - 1)) {
            levels->sampled_word = sampled_word(L, unsharpened, 0.5 * (black + white));
            levels->stable_cells = ~(levels->sampled_word ^ code);
        }
        levels->model_family = L;
        levels->model_pending = 1;
    }
    return 1;
}

static int decode_quad(napa_detector *det, const image_view *im, vec2 q[4],
                       const napa_params *params, int slack, napa_detection *out, double side_level[4],
                       edge_levels *levels, uint64_t *code_out) {
    return decode_sampled_quad(det, im, q, params, slack, out, side_level, levels, code_out, NULL, NULL, SAMPLE_NORMAL,
                               SAMPLE_CALLER_LIMIT, NULL);
}

/* A final decode of a quad adjusted from one already read. `compact` is the
 * rim measurement of that read, shared if both select the same native pixels. */
static int decode_adjusted_quad(napa_detector *det, const image_view *im, vec2 q[4], const napa_params *params,
                                napa_detection *out, double side_level[4], const compact_cells *compact) {
    return decode_sampled_quad(det, im, q, params, 0, out, side_level, NULL, NULL, NULL, NULL, SAMPLE_NORMAL,
                               SAMPLE_CALLER_LIMIT, compact);
}

/* Points on the inner edge of the square's border along one side (0 top, v = 0, then clockwise), for the square
 * mapped by H: where the decoded code (as observed) has a white cell just inside the border, the rising step from
 * the border's black to that white, searched t0..t1 cells in from the outer edge. Each profile must start dark
 * and end light, so a window that starts inside the cell (the frame cut off the edge there too) is skipped. Writes
 * up to max points and their depths in cells (depth, if not NULL); returns the count, and in *cells how many
 * white cells gave one. */
static int inner_edge(const family_layout *L, const image_view *im, const double H[9], int side, uint64_t code,
                      double black, double white, double t0, double t1, double *px, double *py, double *depth,
                      int max, int *cells) {
    enum { N = 25, PER_CELL = 3 };
    const int W = L->width, o = L->outer, G = L->grid;
    int n = 0;
    *cells = 0;
    for (int c = 1; c < W - 1 && n + PER_CELL <= max; c++) {
        int row = side == 0 ? 1 : side == 2 ? W - 2 : c, col = side == 3 ? 1 : side == 1 ? W - 2 : c;
        int g = (row + o) * G + col + o, white_cell = 0;
        for (int k = 0; k < L->nbits; k++)
            if (L->cell[k] == g) white_cell = (int)(code >> (L->nbits - 1 - k) & 1);
        if (!white_cell) continue;
        int got = 0;
        for (int i = 0; i < PER_CELL; i++) {
            double a = (c + (i + 1.0) / (PER_CELL + 1)) / L->cells, prof[N];
            vec2 pts[N];
            for (int j = 0; j < N; j++) {
                double t = (t0 + (t1 - t0) * j / (N - 1)) / L->cells;
                double u = side == 0 || side == 2 ? a : side == 1 ? 1 - t : t;
                double v = side == 1 || side == 3 ? a : side == 2 ? 1 - t : t;
                pts[j] = project(H, u, v);
                prof[j] = sample_bilinear(im, pts[j].x, pts[j].y);
            }
            if (prof[0] > black + 0.3 * (white - black) || prof[N - 1] < black + 0.6 * (white - black)) continue;
            double jc = lobe_centroid(prof, 1, N - 2, 0);
            if (jc < 0) continue;
            int j0 = (int)jc;
            double f = jc - j0;
            px[n] = pts[j0].x + (pts[j0 + 1].x - pts[j0].x) * f;
            py[n] = pts[j0].y + (pts[j0 + 1].y - pts[j0].y) * f;
            if (depth != NULL) depth[n] = t0 + (t1 - t0) * jc / (N - 1);
            n++, got = 1;
        }
        *cells += got;
    }
    return n;
}

/* A side taken from the frame edge leaves its two corners short of the true ones by however much of the border
 * the frame cuts off. The border's inner edge still shows against the white cells next to it, one cell in from
 * the true side: fit a line to it there, and extrapolate the square from that line and the other three sides.
 * Twice: the second pass samples at the cells' corrected positions. Then check the result against what it didn't
 * use: every other side's inner edge must lie a cell in from its outer edge, and the side opposite each cut one
 * must show it. A tilted side that also runs off the frame was fitted to the wrong edge, and a cut of more than a
 * cell, with a row of dark cells inside it that passed for the border, puts the square a cell off: both fail.
 * Returns 0 if a cut side shows its inner edge at fewer than four points or two white cells, the check fails, or a
 * corner would move by more than a cell and a quarter. */
static int extend_cut_sides(const family_layout *L, const image_view *im, const vec2 q[4], int cut, uint64_t code,
                            double black, double white, vec2 out[4]) {
    enum { MAXPTS = 48 };
    double lx[4], ly[4], dx[4], dy[4], inset[4], cell_px = 0, px[MAXPTS], py[MAXPTS], depth[MAXPTS];
    for (int k = 0; k < 4; k++) {
        vec2 a = q[k], b = q[(k + 1) & 3];
        double len = vec_length(b.x - a.x, b.y - a.y);
        lx[k] = a.x, ly[k] = a.y, dx[k] = (b.x - a.x) / len, dy[k] = (b.y - a.y) / len, inset[k] = 0;
        cell_px += len / (4.0 * L->width);
    }
    vec2 cur[4];
    memcpy(cur, q, sizeof cur);
    double H[9];
    for (int pass = 0; pass < 2; pass++) {
        square_to_quad(cur, H);
        /* Depth inward from the outer edge, in cells. The first pass's quad is squeezed toward the frame edge by
         * the cut (up to 0.9 cell): its window holds the inner edge, but not the next cell's rising edge. */
        double t0 = pass ? 0.55 : 0.1, t1 = pass ? 1.45 : 1.35;
        for (int side = 0; side < 4; side++) {
            if (!(cut >> side & 1)) continue;
            int cells, n = inner_edge(L, im, H, side, code, black, white, t0, t1, px, py, NULL, MAXPTS, &cells);
            if (cells < 2 || n < 4) return 0;
            /* Total-least-squares line, then once more without points off it (blur from a dark neighbour). The
             * corrected pass must agree: most of its points on one line. */
            const int measured = n;
            for (int fit = 0; fit < 2; fit++) {
                double mx = 0, my = 0, sxx = 0, syy = 0, sxy = 0;
                for (int i = 0; i < n; i++) mx += px[i] / n, my += py[i] / n;
                for (int i = 0; i < n; i++) {
                    double ex = px[i] - mx, ey = py[i] - my;
                    sxx += ex * ex, syy += ey * ey, sxy += ex * ey;
                }
                double th = 0.5 * atan2(2 * sxy, sxx - syy);
                lx[side] = mx, ly[side] = my, dx[side] = cos(th), dy[side] = sin(th);
                int kept = 0;
                double limit = 0.1 * cell_px > 0.5 ? 0.1 * cell_px : 0.5;
                for (int i = 0; i < n; i++)
                    if (fabs((px[i] - mx) * dy[side] - (py[i] - my) * dx[side]) <= limit) px[kept] = px[i], py[kept++] = py[i];
                if (pass && 4 * kept < 3 * measured) return 0;
                if (kept == n || kept < 4) break;
                n = kept;
            }
            inset[side] = 1.0 / L->cells;
        }
        /* The four lines bound the square inset by a cell on each cut side; map the whole square through it. */
        vec2 in[4];
        for (int k = 0; k < 4; k++) {
            int p = (k + 3) & 3;
            double cross = dx[p] * dy[k] - dy[p] * dx[k];
            if (fabs(cross) < 0.2) return 0;
            double t = ((lx[k] - lx[p]) * dy[k] - (ly[k] - ly[p]) * dx[k]) / cross;
            in[k].x = lx[p] + t * dx[p], in[k].y = ly[p] + t * dy[p];
        }
        double u0 = inset[3], u1 = 1 - inset[1], v0 = inset[0], v1 = 1 - inset[2], Hi[9];
        square_to_quad(in, Hi);
        for (int k = 0; k < 4; k++) {
            double u = (k == 1 || k == 2) ? 1 : 0, v = k >= 2 ? 1 : 0;
            cur[k] = project(Hi, (u - u0) / (u1 - u0), (v - v0) / (v1 - v0));
        }
    }
    square_to_quad(cur, H);
    for (int side = 0; side < 4; side++) {
        if (cut >> side & 1) continue;
        int cells, n = inner_edge(L, im, H, side, code, black, white, 0.55, 1.45, px, py, depth, MAXPTS, &cells);
        if (cells < 2) {
            if (cut >> ((side + 2) & 3) & 1) return 0; /* the one side that tests the extrapolation */
            /* Unchecked, and within a cell of the frame edge: it may run off the frame too. */
            for (int e = 0; e < 2; e++) {
                vec2 c = cur[(side + e) & 3];
                if (c.x < cell_px - 0.5 || c.y < cell_px - 0.5 || c.x > im->w - 0.5 - cell_px || c.y > im->h - 0.5 - cell_px)
                    return 0;
            }
            continue;
        }
        for (int i = 1; i < n; i++) /* median depth: a point blurred by a dark neighbour can't sink it */
            for (int j = i; j > 0 && depth[j - 1] > depth[j]; j--) {
                double t = depth[j];
                depth[j] = depth[j - 1], depth[j - 1] = t;
            }
        double mid = n & 1 ? depth[n / 2] : 0.5 * (depth[n / 2 - 1] + depth[n / 2]);
        if (fabs(mid - 1.0) > 0.1) return 0;
    }
    for (int k = 0; k < 4; k++)
        if (!(vec_length(cur[k].x - q[k].x, cur[k].y - q[k].y) <= 1.25 * cell_px)) return 0;
    memcpy(out, cur, sizeof cur);
    return 1;
}

/* ---------------------------------------------------------------- components */

/* Directions (dx, dy) whose extreme points seed the rough quad, in clockwise angular order (y points
 * down), about 22.5 degrees apart: a corner lies within about 11 degrees of one of them, so its extreme
 * can't slide far along a shallow side. */
static const int16_t comp_dirs[16][2] = {{1, 0},  {2, 1},   {1, 1},   {1, 2},  {0, 1},  {-1, 2}, {-1, 1}, {-2, 1},
                                     {-1, 0}, {-2, -1}, {-1, -1}, {-1, -2}, {0, -1}, {1, -2}, {1, -1}, {2, -1}};


/* Each row supplies one supporting endpoint per direction. Compare two
 * rows, then compare the winner to the saved point by projecting their
 * coordinate difference. This needs no separate array of sixteen scores. */
static inline void update_extrema(component *c, int y, int lx, int rx, int ly, int lx2, int rx2, int aspect) {
    int xscale = aspect > 0 ? aspect : 1, yscale = aspect < 0 ? -aspect : 1;
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
    /* In these boxes every difference projected on (dx, dy) fits a halfword:
     * the largest sum of absolute direction coefficients is three. */
    if (!aspect && c->maxx - c->minx < 8192 && c->maxy - c->miny < 8192) {
        for (int k = 0; k < 16; k += 8) {
            int16x8x2_t dir = vld2q_s16(&comp_dirs[k][0]);
            uint16x8_t positive = vcgtq_s16(dir.val[0], vdupq_n_s16(0));
            int16x8_t xt = vbslq_s16(positive, vdupq_n_s16(rx), vdupq_n_s16(lx));
            int16x8_t yt = vdupq_n_s16(y);
            if (ly != y) {
                int16x8_t xb = vbslq_s16(positive, vdupq_n_s16(rx2), vdupq_n_s16(lx2));
                int16x8_t gain = vmlaq_s16(dir.val[1], dir.val[0], vsubq_s16(xb, xt));
                uint16x8_t lower = vcgtq_s16(gain, vdupq_n_s16(0));
                xt = vbslq_s16(lower, xb, xt);
                yt = vbslq_s16(lower, vdupq_n_s16(ly), yt);
            }
            uint16x8x2_t best = {{vreinterpretq_u16_s16(xt), vreinterpretq_u16_s16(yt)}};
            if (c->has_extrema) {
                uint16x8x2_t old = vld2q_u16(&c->ext[k][0]);
                int16x8_t dx = vreinterpretq_s16_u16(vsubq_u16(best.val[0], old.val[0]));
                int16x8_t dy = vreinterpretq_s16_u16(vsubq_u16(best.val[1], old.val[1]));
                uint16x8_t up = vcgtq_s16(vmlaq_s16(vmulq_s16(dir.val[0], dx), dir.val[1], dy), vdupq_n_s16(0));
                best.val[0] = vbslq_u16(up, best.val[0], old.val[0]);
                best.val[1] = vbslq_u16(up, best.val[1], old.val[1]);
            }
            vst2q_u16(&c->ext[k][0], best);
        }
        c->has_extrema = 1;
        return;
    }
#elif defined(NAPA_SSE2)
    /* Keep (x,y) together: pmaddwd projects four coordinate differences
     * directly onto their directions. comp_dirs signs are constant per group:
     * 0..3 all dx>0, 4..7 and 8..11 all dx<=0, 12..15 only lane 0 has dx<=0. */
    if (!aspect) {
        const __m128i zero = _mm_setzero_si128();
        const __m128i left = _mm_set1_epi32((int)((uint32_t)y << 16 | (uint16_t)lx));
        const __m128i right = _mm_set1_epi32((int)((uint32_t)y << 16 | (uint16_t)rx));
        const __m128i d0 = _mm_loadu_si128((const __m128i *)&comp_dirs[0][0]);
        const __m128i d1 = _mm_loadu_si128((const __m128i *)&comp_dirs[4][0]);
        const __m128i d2 = _mm_loadu_si128((const __m128i *)&comp_dirs[8][0]);
        const __m128i d3 = _mm_loadu_si128((const __m128i *)&comp_dirs[12][0]);
        __m128i p0 = right, p1 = left, p2 = left;
        __m128i p3 = _mm_unpacklo_epi64(_mm_unpacklo_epi32(left, right), right);
        if (ly != y) {
            const __m128i left2 = _mm_set1_epi32((int)((uint32_t)ly << 16 | (uint16_t)lx2));
            const __m128i right2 = _mm_set1_epi32((int)((uint32_t)ly << 16 | (uint16_t)rx2));
            const __m128i b3 = _mm_unpacklo_epi64(_mm_unpacklo_epi32(left2, right2), right2);
            p0 = sse2_select(_mm_cmpgt_epi32(_mm_madd_epi16(_mm_sub_epi16(right2, p0), d0), zero), right2, p0);
            p1 = sse2_select(_mm_cmpgt_epi32(_mm_madd_epi16(_mm_sub_epi16(left2, p1), d1), zero), left2, p1);
            p2 = sse2_select(_mm_cmpgt_epi32(_mm_madd_epi16(_mm_sub_epi16(left2, p2), d2), zero), left2, p2);
            p3 = sse2_select(_mm_cmpgt_epi32(_mm_madd_epi16(_mm_sub_epi16(b3, p3), d3), zero), b3, p3);
        }
        if (c->has_extrema) {
            const __m128i o0 = _mm_loadu_si128((const __m128i *)&c->ext[0][0]);
            const __m128i o1 = _mm_loadu_si128((const __m128i *)&c->ext[4][0]);
            const __m128i o2 = _mm_loadu_si128((const __m128i *)&c->ext[8][0]);
            const __m128i o3 = _mm_loadu_si128((const __m128i *)&c->ext[12][0]);
            p0 = sse2_select(_mm_cmpgt_epi32(_mm_madd_epi16(_mm_sub_epi16(p0, o0), d0), zero), p0, o0);
            p1 = sse2_select(_mm_cmpgt_epi32(_mm_madd_epi16(_mm_sub_epi16(p1, o1), d1), zero), p1, o1);
            p2 = sse2_select(_mm_cmpgt_epi32(_mm_madd_epi16(_mm_sub_epi16(p2, o2), d2), zero), p2, o2);
            p3 = sse2_select(_mm_cmpgt_epi32(_mm_madd_epi16(_mm_sub_epi16(p3, o3), d3), zero), p3, o3);
        }
        _mm_storeu_si128((__m128i *)&c->ext[0][0], p0);
        _mm_storeu_si128((__m128i *)&c->ext[4][0], p1);
        _mm_storeu_si128((__m128i *)&c->ext[8][0], p2);
        _mm_storeu_si128((__m128i *)&c->ext[12][0], p3);
        c->has_extrema = 1;
        return;
    }
#elif defined(NAPA_NO_SIMD) && (defined(__x86_64__) || defined(_M_X64))
    if (!aspect) {
        static const int32_t dx_lut[16] = {1, 2, 1, 1, 0, -1, -1, -2, -1, -2, -1, -1, 0, 1, 1, 2};
        static const int32_t dy_lut[16] = {0, 1, 1, 2, 1, 2, 1, 1, 0, -1, -1, -2, -1, -2, -1, -1};
        int32_t px[16], py[16];
        for (int k = 0; k < 16; k++) {
            px[k] = dx_lut[k] > 0 ? rx : lx;
            py[k] = y;
        }
        if (ly != y) {
            const int32_t dyy = ly - y;
            for (int k = 0; k < 16; k++) {
                const int32_t x2 = dx_lut[k] > 0 ? rx2 : lx2;
                const int pick = dx_lut[k] * (x2 - px[k]) + dy_lut[k] * dyy > 0;
                px[k] = pick ? x2 : px[k];
                py[k] = pick ? ly : py[k];
            }
        }
        if (c->has_extrema) {
            int32_t ox[16], oy[16];
            for (int k = 0; k < 16; k++) {
                ox[k] = c->ext[k][0];
                oy[k] = c->ext[k][1];
            }
            for (int k = 0; k < 16; k++) {
                const int pick = dx_lut[k] * (px[k] - ox[k]) + dy_lut[k] * (py[k] - oy[k]) > 0;
                ox[k] = pick ? px[k] : ox[k];
                oy[k] = pick ? py[k] : oy[k];
            }
            for (int k = 0; k < 16; k++) {
                c->ext[k][0] = (uint16_t)ox[k];
                c->ext[k][1] = (uint16_t)oy[k];
            }
        } else {
            for (int k = 0; k < 16; k++) {
                c->ext[k][0] = (uint16_t)px[k];
                c->ext[k][1] = (uint16_t)py[k];
            }
        }
        c->has_extrema = 1;
        return;
    }
#endif
    for (int k = 0; k < 16; k++) {
        int dx = comp_dirs[k][0] * xscale, dy = comp_dirs[k][1] * yscale;
        int x = dx > 0 ? rx : lx, yy = y;
        int x2 = dx > 0 ? rx2 : lx2;
        if (dx * (x2 - x) + dy * (ly - y) > 0) x = x2, yy = ly;
        if (!c->has_extrema || dx * (x - c->ext[k][0]) + dy * (yy - c->ext[k][1]) > 0) {
            c->ext[k][0] = (uint16_t)x;
            c->ext[k][1] = (uint16_t)yy;
        }
    }
    c->has_extrema = 1;
}

static void comp_flush_row(component *c) {
    int x0 = c->work.rows.x0, x1 = c->work.rows.x1, y = c->work.rows.y;
    update_extrema(c, y, x0, x1, y, x0, x1, c->work.rows.aspect);
}

/* Runs arrive in raster order with the pending row initially at -1. */
static void comp_add_run(component *c, const napa_run *r) {
    if (r->y != c->work.rows.y) {
        if (c->work.rows.y >= 0) comp_flush_row(c);
        c->work.rows.y = r->y, c->work.rows.x0 = r->x0;
    }
    c->work.rows.x1 = r->x1;
    c->count += r->x1 - r->x0 + 1;
}

/* Row-pair runs (label_row_pair). The first dark bit at or after x, and the last at or before x, of a
 * row known to have one there. */
static int first_bit(const uint64_t *b, int x) {
    int w = x >> 6;
    uint64_t v = b[w] & (~(uint64_t)0 << (x & 63));
    while (!v) v = b[++w];
    return 64 * w + napa_ctz64(v);
}

static int last_bit(const uint64_t *b, int x) {
    int w = x >> 6;
    uint64_t v = b[w] & (~(uint64_t)0 >> (63 - (x & 63)));
    while (!v) v = b[--w];
    return 64 * w + 63 - napa_clz64(v);
}

/* Samples x0..x1 dark in both rows a and b. */
#ifdef NAPA_SSE2
static NAPA_FORCE_INLINE int bits_count_both_impl(const uint64_t *a, const uint64_t *b, int x0, int x1, const int hw) {
    int high = x1 - (x0 & ~7);
    if (high < 64) {
        uint64_t va, vb;
        memcpy(&va, (const uint8_t *)a + (x0 >> 3), sizeof va);
        memcpy(&vb, (const uint8_t *)b + (x0 >> 3), sizeof vb);
        uint64_t v = ((va & vb) << (63 - high)) >> (63 - (x1 - x0));
        return INDEX_POPCOUNT(hw, v);
    }
    int w = x0 >> 6, last = x1 >> 6, count = 0;
    uint64_t v = a[w] & b[w] & (~(uint64_t)0 << (x0 & 63));
    for (; w < last; w++, v = a[w] & b[w]) count += INDEX_POPCOUNT(hw, v);
    return count + INDEX_POPCOUNT(hw, v & (~(uint64_t)0 >> (63 - (x1 & 63))));
}
static int bits_count_both(const uint64_t *a, const uint64_t *b, int x0, int x1) {
    return bits_count_both_impl(a, b, x0, x1, 0);
}
#elif defined(NAPA_NO_SIMD) && (defined(__x86_64__) || defined(_M_X64))
static int bits_count_both(const uint64_t *a, const uint64_t *b, int x0, int x1) {
    int high = x1 - (x0 & ~7);
    if (high < 64) {
        uint64_t va, vb;
        memcpy(&va, (const uint8_t *)a + (x0 >> 3), sizeof va);
        memcpy(&vb, (const uint8_t *)b + (x0 >> 3), sizeof vb);
        return napa_popcount64(((va & vb) << (63 - high)) >> (63 - (x1 - x0)));
    }
    int w = x0 >> 6, last = x1 >> 6, count = 0;
    uint64_t v = a[w] & b[w] & (~(uint64_t)0 << (x0 & 63));
    for (; w < last; w++, v = a[w] & b[w]) count += napa_popcount64(v);
    return count + napa_popcount64(v & (~(uint64_t)0 >> (63 - (x1 & 63))));
}
#else
static int bits_count_both(const uint64_t *a, const uint64_t *b, int x0, int x1) {
    int w = x0 >> 6, last = x1 >> 6, count = 0;
    uint64_t v = a[w] & b[w] & (~(uint64_t)0 << (x0 & 63));
    for (; w < last; w++, v = a[w] & b[w]) count += napa_popcount64(v);
    return count + napa_popcount64(v & (~(uint64_t)0 >> (63 - (x1 & 63))));
}
#endif

/* Both rows of a pair, y (x0t..x1t) and y + 1 (x0b..x1b), in one update: comp_flush_row on the top row, then on
 * the bottom row. Per direction the bottom row's value replaces the top row's only when strictly greater, so the
 * winner of the two is the one the two strict updates in raster order would keep. */
static void comp_flush_two(component *c, int y, int x0t, int x1t, int x0b, int x1b) {
    update_extrema(c, y, x0t, x1t, y + 1, x0b, x1b, c->work.rows.aspect);
}

/* Fold the pending row pair into the extremes: its top row, then its bottom row, as comp_add_run's
 * flushes would. A negative x1 is -x1 - 1 of a union run whose last dark sample is still to find. */
static void comp_flush_pair(component *c, const uint64_t *bits, int stride) {
    if (c->work.rows.pair_y == -2) {
        /* The runs read so far fill a rectangle across the component's width.
         * Its first or last row supplies each exact extremum. */
        const int bottom = c->work.rows.y;
        for (int k = 0; k < 16; k++) {
            c->ext[k][0] = (uint16_t)(comp_dirs[k][0] > 0 ? c->maxx : c->minx);
            c->ext[k][1] = (uint16_t)(comp_dirs[k][1] > 0 ? bottom : c->miny);
        }
        c->has_extrema = 1;
        c->work.rows.pair_y = -1;
        return;
    }
    if (c->work.rows.pair_y < 0) return;
    const uint64_t *t = bits + (size_t)c->work.rows.pair_y * stride;
    const int y = c->work.rows.pair_y;
    const int tx0 = c->work.rows.top_x0, bx0 = c->work.rows.bot_x0;
    const int top_x1 = c->work.rows.top_x1, bot_x1 = c->work.rows.bot_x1;
    const int tx1 = tx0 < 0 ? 0 : top_x1 >= 0 ? top_x1 : last_bit(t, -top_x1 - 1);
    const int bx1 = bx0 < 0 ? 0 : bot_x1 >= 0 ? bot_x1 : last_bit(t + stride, -bot_x1 - 1);
    if (tx0 >= 0 && bx0 >= 0) {
        comp_flush_two(c, y, tx0, tx1, bx0, bx1);
        c->work.rows.y = y + 1, c->work.rows.x0 = bx0, c->work.rows.x1 = bx1;
        return;
    }
    if (tx0 >= 0) c->work.rows.y = y, c->work.rows.x0 = tx0, c->work.rows.x1 = tx1;
    else if (bx0 >= 0) c->work.rows.y = y + 1, c->work.rows.x0 = bx0, c->work.rows.x1 = bx1;
    else return;
    comp_flush_row(c);
}

/* comp_add_run for row-pair runs, which arrive pair by pair: runs dark in the top row left to right,
 * then the rest left to right (label_row_pair). A union run dark in one row only is exactly that row's
 * run. One dark in both counts its samples as its length plus the columns dark in both rows, and its
 * rows' extents come from the dark bits: the top row's last only at the flush. Runs dark in the bottom
 * row arrive in two sweeps, so its extents take the outermost. */
static NAPA_FORCE_INLINE void comp_add_pair_run(component *c, const napa_run *r, const uint64_t *bits, int stride) {
    const int pair_y = r->y & ~1;
    if (c->count == 0 || c->work.rows.pair_y == -2) {
        const int first_y = r->y + (r->rows == 2);
        const int expected_y = c->count ? c->work.rows.y + 1 : c->miny;
        if (first_y == expected_y && r->x0 == c->minx && r->x1 == c->maxx) {
            const int width = r->x1 - r->x0 + 1;
            const uint64_t *top = bits + (size_t)r->y * stride;
            if (r->rows != 3 || bits_count_both(top, top + stride, r->x0, r->x1) == width) {
                c->count += r->rows == 3 ? 2 * width : width;
                c->work.rows.y = first_y + (r->rows == 3);
                c->work.rows.pair_y = -2;
                return;
            }
        }
    }
    if (pair_y != c->work.rows.pair_y) {
        comp_flush_pair(c, bits, stride);
        c->work.rows.pair_y = pair_y, c->work.rows.top_x0 = c->work.rows.bot_x0 = -1;
    }
    if (r->rows == 3) {
        const uint64_t *t = bits + (size_t)r->y * stride, *b = t + stride;
        c->count += r->x1 - r->x0 + 1 + bits_count_both(t, b, r->x0, r->x1);
        if (c->work.rows.top_x0 < 0) c->work.rows.top_x0 = first_bit(t, r->x0);
        c->work.rows.top_x1 = -r->x1 - 1;
        /* The first such run is the leftmost dark in the bottom row so far: only top-row runs came before. */
        if (c->work.rows.bot_x0 < 0) c->work.rows.bot_x0 = first_bit(b, r->x0);
        c->work.rows.bot_x1 = -r->x1 - 1;
        return;
    }
    c->count += r->x1 - r->x0 + 1;
    if (!(r->y & 1) && r->rows == 1) {
        if (c->work.rows.top_x0 < 0) c->work.rows.top_x0 = r->x0;
        c->work.rows.top_x1 = r->x1;
    } else if (c->work.rows.bot_x0 < 0) {
        c->work.rows.bot_x0 = r->x0, c->work.rows.bot_x1 = r->x1;
    } else {
        /* Runs are disjoint: compare with the range of the run holding the current extreme. */
        if (r->x0 < c->work.rows.bot_x0) c->work.rows.bot_x0 = r->x0;
        if (r->x1 > (c->work.rows.bot_x1 >= 0 ? c->work.rows.bot_x1 : -c->work.rows.bot_x1 - 1)) c->work.rows.bot_x1 = r->x1;
    }
}

static double quad_area_pts(int p[4][2]) {
    int acx = p[2][0] - p[0][0], acy = p[2][1] - p[0][1];
    int bdx = p[3][0] - p[1][0], bdy = p[3][1] - p[1][1];
    return 0.5 * fabs((double)((int64_t)acx * bdy - (int64_t)acy * bdx));
}

/* The component holding piece r, once split_pieces has joined pieces: a joined piece's count holds
 * -(parent + 1), and parents are earlier pieces, so the root is the component's first. */
static int32_t joined_root(blob_box *B, int32_t r) {
    while (B[r].count < 0) {
        int32_t p = -B[r].count - 1;
        if (B[p].count < 0) B[r].count = B[p].count; /* path halving */
        r = p;
    }
    return r;
}

static int grow_pieces(napa_detector *det, size_t n) {
    if (n <= det->piece_capacity) return 0;
    size_t cap = det->piece_capacity ? 2 * det->piece_capacity : 64;
    void *p;
    if ((p = realloc(det->pieces, cap * sizeof(component))) == NULL) return -1;
    det->pieces = (component *)p;
    if ((p = realloc(det->piece_root, cap * sizeof(int32_t))) == NULL) return -1;
    det->piece_root = (int32_t *)p;
    if ((p = realloc(det->piece_cand, cap * sizeof(int32_t))) == NULL) return -1;
    det->piece_cand = (int32_t *)p;
    if ((p = realloc(det->piece_next, cap * sizeof(int32_t))) == NULL) return -1;
    det->piece_next = (int32_t *)p;
    det->piece_capacity = cap;
    return 0;
}

/* Level coordinates stay below NAPA_MAX_SIDE, so a box's minx has a spare top bit: it marks a component seen this stage. */
#define PIECE_SEEN 0x8000u
typedef char napa_side_fits_15_bits[NAPA_MAX_SIDE < 0x8000 ? 1 : -1]; /* coordinates leave PIECE_SEEN's bit free */

/* Split-piece eligibility uses box density, independently of the whole quad's fill. */
static int box_is_sparse(int count, int width, int height) {
    return (double)count / ((double)width * height) < 0.2;
}

static int ordinary_box_in_band(int small, int big, int min_size, int max_size) {
    return small >= min_size && big <= max_size && big <= 8 * small;
}

/* Large fine-grid outlines can merge into the background at coarser levels.
 * Defer them until ordinary proposals finish, retaining their finer outlines. */
static int dense_whole_needs_deferral(int base, int s, int last, int width, int height) {
    return base == 1 && s <= 2 && !last && width > 72 && height > 72;
}

/* Whether the candidate loop sets an ordinary whole aside for the terminal replay (remember_fine_whole) instead of
 * trying it now: undersized for the search, or dense on a fine level. The threaded pre-pass numbers the wholes it works
 * out ahead by this same test (whole_index), so the two must agree. */
static int whole_set_aside(int base, int lo, int s, int last, int width, int height) {
    return (base > 1 && (width < lo || height < lo)) || dense_whole_needs_deferral(base, s, last, width, height);
}

static int reserve_fine_whole(napa_detector *det, size_t index) {
    if (index >= det->fine_whole_capacity) {
        size_t cap = det->fine_whole_capacity ? 2 * det->fine_whole_capacity : 64;
        if (cap < det->fine_whole_capacity || cap <= index || cap > SIZE_MAX / sizeof(fine_whole)) return 0;
        fine_whole *p = (fine_whole *)realloc(det->fine_wholes, cap * sizeof(fine_whole));
        if (p == NULL) return 0;
        det->fine_wholes = p;
        det->fine_whole_capacity = cap;
    }
    return 1;
}

static int remember_fine_whole(napa_detector *det, size_t index, const component *shape, int stride, int terminal) {
    if (!reserve_fine_whole(det, index)) return 0;
    det->fine_wholes[index].shape = *shape;
    det->fine_wholes[index].stride = stride;
    det->fine_wholes[index].terminal = terminal;
    return 1;
}

/* Propose component r as piece n if it passes the candidate size and shape test on its own, the first time it
 * is seen this stage. Returns the new piece count, or -1 when out of memory. */
static int propose_piece(napa_detector *det, int32_t r, int n, int lo, int hi, int dense) {
    blob_box *B = det->boxes;
    if (B[r].minx & PIECE_SEEN) return n;
    int w = B[r].maxx - B[r].minx + 1, h = B[r].maxy - B[r].miny + 1;
    B[r].minx |= PIECE_SEEN;
    int small = w < h ? w : h, big = w > h ? w : h;
    if (small < lo || big > hi || big > 8 * small || (dense && small > 72) || (double)B[r].count < 0.2 * (double)w * h)
        return n;
    if (grow_pieces(det, (size_t)n + 1) != 0) return -1;
    component *c = &det->pieces[n];
    c->boxed_outline = 0;
    c->count = 0;
    c->has_extrema = 0;
    c->work.rows.aspect = 0;
    c->work.rows.y = -1;
    c->minx = B[r].minx & ~PIECE_SEEN, c->maxx = B[r].maxx, c->miny = B[r].miny, c->maxy = B[r].maxy;
    det->piece_root[n] = r;
    return n + 1;
}

/* One stage of split_pieces: E holds *n_pairs run pairs. Rewrite them as pairs of the components they
 * join so far (dropping pairs already joined), propose each such component that passes the candidate
 * size and shape test on its own, then join the pairs. Returns the new piece count, or -1. */
static int join_pairs(napa_detector *det, int32_t *E, size_t *n_pairs, int n, int lo, int hi, int dense) {
    blob_box *B = det->boxes;
    const int32_t *P = det->parent;
    size_t ne = 0;
    for (size_t e = 0; e < *n_pairs; e += 2) {
        int32_t ra = joined_root(B, -P[E[e]] - 1), rb = joined_root(B, -P[E[e + 1]] - 1);
        if (ra == rb) continue; /* joined another way */
        E[ne++] = ra;
        E[ne++] = rb;
        if ((n = propose_piece(det, ra, n, lo, hi, dense)) < 0 || (n = propose_piece(det, rb, n, lo, hi, dense)) < 0)
            return -1;
    }
    *n_pairs = ne;
    /* The later component merges into the earlier one. Every component a join touches is the root of a pair
     * already reached here, so clearing marks pair by pair leaves none in a box that is read. */
    for (size_t e = 0; e < ne; e += 2) {
        B[E[e]].minx &= ~PIECE_SEEN;
        B[E[e + 1]].minx &= ~PIECE_SEEN;
        int32_t ra = joined_root(B, E[e]), rb = joined_root(B, E[e + 1]);
        if (ra == rb) continue;
        int32_t root = ra < rb ? ra : rb, child = ra < rb ? rb : ra;
        blob_box *t = &B[root], *c = &B[child];
        t->count += c->count;
        if (c->minx < t->minx) t->minx = c->minx;
        if (c->miny < t->miny) t->miny = c->miny;
        if (c->maxx > t->maxx) t->maxx = c->maxx;
        if (c->maxy > t->maxy) t->maxy = c->maxy;
        c->count = -root - 1;
    }
    return n;
}

/* split_touching: the level was labelled with necks and corner contacts left unjoined. A tag whose border
 * touches another dark shape only at a corner (an AprilGrid's corner squares, a checkerboard) is one
 * eight-connected blob with it, which isn't tag-shaped; anti-aliasing often leaves a one-sample neck at
 * such a corner instead. Join the necks, then the corners, proposing the pieces on either side of each
 * before it is joined: the finest pieces separate tags at necks, the next keep a tag whole where its own
 * thin border has necks. Supported filled-corner edges were never recorded, so afterwards the boxes
 * are the same blobs as ordinary detection. Returns the number of pieces,
 * neck-stage pieces first (*fine of them), or -1 when out of memory. */
static int split_pieces(napa_detector *det, int lo, int hi, int dense, int *fine) {
    int n = join_pairs(det, det->neck, &det->neck_n, 0, lo, hi, dense);
    if (n < 0) return -1;
    *fine = n;
    /* Each neck pair's components' roots now, before corner joins (and path halving) pass them by. */
    for (size_t e = 0; e < det->neck_n; e++) det->neck_root[e] = joined_root(det->boxes, det->neck[e]);
    return join_pairs(det, det->diag, &det->diag_n, n, lo, hi, dense);
}

/* Whether a found tag touches dark shapes at its corners, as grid tags do: just outside at least three corners,
 * diagonally, the image is darker than halfway between the tag's border there and its quiet zone. (A tag lying on
 * grass or against an edge has dark beyond one or two corners.) Families with
 * data cells outside the border have them where these samples fall, so their boards may not be recognised. */
static int corners_touch(const image_view *view, const napa_detection *d, double cells) {
    const double *c = d->corners;
    int dark = 0;
    for (int k = 0; k < 4; k++) {
        int a = (k + 3) & 3, b = (k + 1) & 3, n = (k + 2) & 3;
        /* One cell along each side, away from the corner's two neighbours. */
        double ux = (c[2 * k] - c[2 * b]) / cells, uy = (c[2 * k + 1] - c[2 * b + 1]) / cells;
        double vx = (c[2 * k] - c[2 * a]) / cells, vy = (c[2 * k + 1] - c[2 * a + 1]) / cells;
        double outside = sample_bilinear(view, c[2 * k] + 0.6 * (ux + vx), c[2 * k + 1] + 0.6 * (uy + vy));
        double border = sample_bilinear(view, c[2 * k] - 0.5 * (ux + vx), c[2 * k + 1] - 0.5 * (uy + vy));
        /* The quiet zone beside the side from this corner to the next. */
        double qx = 0.5 * (c[2 * k] + c[2 * b]) + 0.6 * 0.5 * (vx + (c[2 * b] - c[2 * n]) / cells);
        double qy = 0.5 * (c[2 * k + 1] + c[2 * b + 1]) + 0.6 * 0.5 * (vy + (c[2 * b + 1] - c[2 * n + 1]) / cells);
        dark += outside < 0.5 * (border + sample_bilinear(view, qx, qy));
    }
    return dark >= 3;
}

/* Coverage is queried for every proposal. Compute each accepted centre once, preserving
 * corner summation order; caches have the same logical lengths as their output buffers. */
static int save_center(vec2 **centers, size_t *capacity, int index, const napa_detection *d) {
    if ((size_t)index >= *capacity) {
        size_t cap = *capacity ? 2 * *capacity : 64;
        if (cap <= (size_t)index) cap = (size_t)index + 1;
        if (cap > SIZE_MAX / sizeof(vec2)) return 0;
        vec2 *p = (vec2 *)realloc(*centers, cap * sizeof(vec2));
        if (p == NULL) return 0;
        *centers = p;
        *capacity = cap;
    }
    vec2 c = {0, 0};
    for (int k = 0; k < 4; k++) {
        c.x += d->corners[2 * k] * 0.25;
        c.y += d->corners[2 * k + 1] * 0.25;
    }
    (*centers)[index] = c;
    return 1;
}

/* A centre-distance hit alone does not establish overlap for an oblique tag.
 * Only suppress a point in the decoded convex footprint; accept either winding. */
static NAPA_FORCE_INLINE int detection_contains(const napa_detection *d, double x, double y) {
    int positive = 0, negative = 0;
    for (int k = 0; k < 4; k++) {
        int j = (k + 1) & 3;
        double ax = d->corners[2 * k], ay = d->corners[2 * k + 1];
        double bx = d->corners[2 * j], by = d->corners[2 * j + 1];
        double cross = (bx - ax) * (y - ay) - (by - ay) * (x - ax);
        if (!isfinite(cross)) return 0;
        positive |= cross > 0;
        negative |= cross < 0;
        if (positive && negative) return 0;
    }
    return positive || negative;
}

/* Return the first distance hit as index+1, keeping the common negative search
 * independent of quad loads and the cold footprint calculation. */
static NAPA_FORCE_INLINE int first_near(const vec2 *centers, int n, double x, double y, double radius) {
    int i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
    const float64x2_t xx = vdupq_n_f64(x), yy = vdupq_n_f64(y), rr = vdupq_n_f64(radius);
    /* Skip four distant centres together, then locate the first hit in scalar order. */
    for (; sizeof(vec2) == 2 * sizeof(double) && n - i >= 4; i += 4) {
        double xy[8];
        memcpy(xy, centers + i, sizeof xy);
        float64x2x2_t a = vld2q_f64(xy), b = vld2q_f64(xy + 4);
        uint64x2_t ma = vcltq_f64(vaddq_f64(vabdq_f64(a.val[0], xx), vabdq_f64(a.val[1], yy)), rr);
        uint64x2_t mb = vcltq_f64(vaddq_f64(vabdq_f64(b.val[0], xx), vabdq_f64(b.val[1], yy)), rr);
        if (vmaxvq_u32(vreinterpretq_u32_u64(vorrq_u64(ma, mb)))) break;
    }
#endif
    for (; i < n; i++)
        if (fabs(centers[i].x - x) + fabs(centers[i].y - y) < radius) return i + 1;
    return 0;
}

/* Start at a known distance hit, then search only its unvisited tail. Every centre
 * is tested once even when the first close tag has a disjoint oblique footprint. */
static NAPA_NOINLINE int covered_tail(const napa_detection *out, const vec2 *centers, int n, int start,
                                     double x, double y, double radius) {
    for (int i = start; i < n;) {
        if (detection_contains(&out[i], x, y)) return 1;
        int next = first_near(centers + i + 1, n - i - 1, x, y, radius);
        if (!next) return 0;
        i += next;
    }
    return 0;
}

static NAPA_FORCE_INLINE int covered_footprint(const napa_detection *out, const vec2 *centers, int n,
                                              double x, double y, double radius) {
    int first = first_near(centers, n, x, y, radius);
    return first && covered_tail(out, centers, n, first - 1, x, y, radius);
}

static int duplicate_near(const vec2 *centers, int n, const napa_detection *d, vec2 *point, double *radius) {
    double cx = 0, cy = 0;
    for (int k = 0; k < 4; k++) {
        cx += d->corners[2 * k] * 0.25;
        cy += d->corners[2 * k + 1] * 0.25;
    }
    double size = fabs(d->corners[0] - d->corners[4]) + fabs(d->corners[1] - d->corners[5]);
    point->x = cx, point->y = cy;
    *radius = 0.25 * size + 2.0;
    return first_near(centers, n, cx, cy, *radius);
}

static int already_found_footprint(const napa_detection *out, const vec2 *centers, int n, const napa_detection *d) {
    vec2 point;
    double radius;
    int first = duplicate_near(centers, n, d, &point, &radius);
    return first && covered_tail(out, centers, n, first - 1, point.x, point.y, radius);
}

/* ---------------------------------------------------------------- detect */

/* Tile contrast floor from a histogram of neighbouring-sample differences (clamped to 63): `sigmas`
 * times the noise. The median absolute difference of neighbouring samples is about 0.95 sigma for
 * Gaussian noise, and a flat noisy tile neighbourhood spans about 5.5 sigma, so a floor of 6 sigma
 * keeps noise from forming dark networks. The caller supplies the cap for this grid. */
static int hist_median(const uint32_t hist[64], uint32_t n) {
    uint32_t seen = 0;
    int median = 0;
    while (median < 63 && (seen += hist[median]) < (n + 1) / 2) median++;
    return median;
}

static int floor_from(const uint32_t hist[64], uint32_t n, int min_contrast, double sigmas, int cap) {
    const int median = hist_median(hist, n);
    int floor = (int)(sigmas * median / 0.954 + 0.5);
    if (floor > cap) floor = cap;
    return floor > min_contrast ? floor : min_contrast;
}

/* Whether floor_from's histogram could come from sensor noise alone (NAPA_NEAR_EQUAL): a printed board's flat cells
 * leave many more neighbouring samples equal than noise of the same median spread. */
static int noise_spread(const uint32_t hist[64], uint32_t n) {
    const int median = hist_median(hist, n);
    if (median == 0) return 0;
    const double expected = NAPA_NEAR_EQUAL * n / median;
    return (double)hist[0] + hist[1] - expected <= NAPA_NOISE_EXCESS * sqrt(expected);
}

/* out[i] = min(|row[2i + 1] - row[2i]|, 63) for i < n: neighbouring-sample differences, 16 at a time. */
#ifdef NAPA_SSSE3_DISPATCH
__attribute__((target("popcnt"))) static NAPA_NOINLINE void comp_add_pair_runs_popcnt(
    component *cands, const napa_run *R, const int32_t *list, int nl, const uint64_t *bits, int stride) {
    for (int k = 0; k < nl; k++) {
        component *c = &cands[list[2 * k + 1]];
        const napa_run *r = &R[list[2 * k]];
        const int pair_y = r->y & ~1;
        if (c->count == 0 || c->work.rows.pair_y == -2) {
            const int first_y = r->y + (r->rows == 2);
            const int expected_y = c->count ? c->work.rows.y + 1 : c->miny;
            if (first_y == expected_y && r->x0 == c->minx && r->x1 == c->maxx) {
                const int width = r->x1 - r->x0 + 1;
                const uint64_t *top = bits + (size_t)r->y * stride;
                if (r->rows != 3 || bits_count_both_impl(top, top + stride, r->x0, r->x1, 1) == width) {
                    c->count += r->rows == 3 ? 2 * width : width;
                    c->work.rows.y = first_y + (r->rows == 3);
                    c->work.rows.pair_y = -2;
                    continue;
                }
            }
        }
        if (pair_y != c->work.rows.pair_y) {
            comp_flush_pair(c, bits, stride);
            c->work.rows.pair_y = pair_y, c->work.rows.top_x0 = c->work.rows.bot_x0 = -1;
        }
        if (r->rows == 3) {
            const uint64_t *t = bits + (size_t)r->y * stride, *b = t + stride;
            c->count += r->x1 - r->x0 + 1 + bits_count_both_impl(t, b, r->x0, r->x1, 1);
            if (c->work.rows.top_x0 < 0) c->work.rows.top_x0 = first_bit(t, r->x0);
            c->work.rows.top_x1 = -r->x1 - 1;
            if (c->work.rows.bot_x0 < 0) c->work.rows.bot_x0 = first_bit(b, r->x0);
            c->work.rows.bot_x1 = -r->x1 - 1;
            continue;
        }
        c->count += r->x1 - r->x0 + 1;
        if (!(r->y & 1) && r->rows == 1) {
            if (c->work.rows.top_x0 < 0) c->work.rows.top_x0 = r->x0;
            c->work.rows.top_x1 = r->x1;
        } else if (c->work.rows.bot_x0 < 0) {
            c->work.rows.bot_x0 = r->x0, c->work.rows.bot_x1 = r->x1;
        } else {
            if (r->x0 < c->work.rows.bot_x0) c->work.rows.bot_x0 = r->x0;
            const int end = c->work.rows.bot_x1;
            const int prev_x1 = end >= 0 ? end : -end - 1;
            if (r->x1 > prev_x1) c->work.rows.bot_x1 = r->x1;
        }
    }
}
#if !defined(_MSC_VER)
__attribute__((target("popcnt,bmi2"))) static NAPA_NOINLINE void comp_add_pair_runs_bmi2(
    component *cands, const napa_run *R, const int32_t *list, int nl, const uint64_t *bits, int stride) {
    for (int k = 0; k < nl; k++) {
        component *c = &cands[list[2 * k + 1]];
        const napa_run *r = &R[list[2 * k]];
        const int pair_y = r->y & ~1;
        if (c->count == 0 || c->work.rows.pair_y == -2) {
            const int first_y = r->y + (r->rows == 2);
            const int expected_y = c->count ? c->work.rows.y + 1 : c->miny;
            if (first_y == expected_y && r->x0 == c->minx && r->x1 == c->maxx) {
                const int width = r->x1 - r->x0 + 1;
                const uint64_t *top = bits + (size_t)r->y * stride;
                if (r->rows != 3 || bits_count_both_impl(top, top + stride, r->x0, r->x1, 1) == width) {
                    c->count += r->rows == 3 ? 2 * width : width;
                    c->work.rows.y = first_y + (r->rows == 3);
                    c->work.rows.pair_y = -2;
                    continue;
                }
            }
        }
        if (pair_y != c->work.rows.pair_y) {
            comp_flush_pair(c, bits, stride);
            c->work.rows.pair_y = pair_y, c->work.rows.top_x0 = c->work.rows.bot_x0 = -1;
        }
        if (r->rows == 3) {
            const uint64_t *t = bits + (size_t)r->y * stride, *b = t + stride;
            c->count += r->x1 - r->x0 + 1 + bits_count_both_impl(t, b, r->x0, r->x1, 1);
            if (c->work.rows.top_x0 < 0) c->work.rows.top_x0 = first_bit(t, r->x0);
            c->work.rows.top_x1 = -r->x1 - 1;
            if (c->work.rows.bot_x0 < 0) c->work.rows.bot_x0 = first_bit(b, r->x0);
            c->work.rows.bot_x1 = -r->x1 - 1;
            continue;
        }
        c->count += r->x1 - r->x0 + 1;
        if (!(r->y & 1) && r->rows == 1) {
            if (c->work.rows.top_x0 < 0) c->work.rows.top_x0 = r->x0;
            c->work.rows.top_x1 = r->x1;
        } else if (c->work.rows.bot_x0 < 0) {
            c->work.rows.bot_x0 = r->x0, c->work.rows.bot_x1 = r->x1;
        } else {
            if (r->x0 < c->work.rows.bot_x0) c->work.rows.bot_x0 = r->x0;
            const int end = c->work.rows.bot_x1;
            const int prev_x1 = end >= 0 ? end : -end - 1;
            if (r->x1 > prev_x1) c->work.rows.bot_x1 = r->x1;
        }
    }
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
#elif defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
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
        uint32_t hist[64];
        memset(h4, 0, sizeof h4);
        int x0 = rx * NAPA_REGION, x1 = x0 + NAPA_REGION < lw ? x0 + NAPA_REGION : lw;
        int y1 = (ry + 1) * NAPA_REGION < lh ? (ry + 1) * NAPA_REGION : lh;
        int pairs = (x1 - x0) / 2;
        uint32_t n = 0;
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
        uint32_t h4[4][64], hist[64], n = 0;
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
        }
        for (int k = 0; k < 64; k++) {
            hist[k] = h4[0][k] + h4[1][k] + h4[2][k] + h4[3][k];
            n += hist[k], all[k] += hist[k];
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

/* Chunk k (64 rows) of the rows the noise floors skipped (all but every 8th); inverted for reversed families. */
/* On ARM, ask for the next source row while this one is gathered: on a wide frame each row is a fresh stretch of
 * memory. A prefetch is only a hint; it reads nothing and never faults. */
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(NAPA_NO_SIMD)
#define ROW_PREFETCH(p, n) do { __builtin_prefetch((p), 0, 0); if ((n) > 64) __builtin_prefetch((p) + 64, 0, 0); } while (0)
#else
#define ROW_PREFETCH(p, n) ((void)0)
#endif

enum { GATHER_ROWS = 64 };

static void gather_rest(void *arg, int k, int worker) {
    (void)worker;
    gather_job *job = (gather_job *)arg;
    const int y1 = (k + 1) * GATHER_ROWS < job->lh ? (k + 1) * GATHER_ROWS : job->lh;
    for (int y = k * GATHER_ROWS; y < y1; y++) {
        uint8_t *row = job->det->level + (size_t)y * job->lw;
#if defined(NAPA_LINUX_AARCH64) && defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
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
    if (ry-- == 0) {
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
    const int y0 = ry * NAPA_REGION, y1 = y0 + NAPA_REGION < job->lh ? y0 + NAPA_REGION : job->lh;
    for (int y = y0; y < y1; y += 8)
        gather_image_row(g->det->level + (size_t)y * g->lw, g->img + (size_t)y * g->s * g->stride, g->lw, g->s, g->width, g->det->ssse3);
    floor_row_regions(arg, ry, worker);
    if (g->invert)
        for (int y = y0; y < y1; y += 8) invert_bytes(g->det->level + (size_t)y * g->lw, (size_t)g->lw);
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
    while (limit < 63 && (int)(sigmas * (limit + 1) / 0.954 + 0.5) <= minimum) limit++;
    const int pairs = lw / 2, rows = (lh + 7) / 8;
    int need = (pairs * rows + 1) / 2;
    for (int r = 0; r < rows; r++) {
        /* Visit alternating sample rows first so an early decision spans the frame. */
        const int y = r < (rows + 1) / 2 ? 16 * r : 16 * (r - (rows + 1) / 2) + 8;
        const uint8_t *row = level + (size_t)y * lw;
        int n = 0, k = 0;
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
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
        uint8_t *p = (uint8_t *)realloc(det->floors, (size_t)cols * rows);
        if (p == NULL) return -1;
        det->floors = p;
        det->floor_alloc = (size_t)cols * rows;
    }
    if ((size_t)rows > det->floor_hist_rows) {
        uint32_t (*p)[64] = (uint32_t (*)[64])realloc(det->floor_hist, (size_t)rows * sizeof *p);
        if (p == NULL) return -1;
        det->floor_hist = p;
        det->floor_hist_rows = (size_t)rows;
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
            int *p = (int *)realloc(det->rake_done, (size_t)chunks * sizeof(int));
            if (p == NULL) return -1;
            det->rake_done = p, det->rake_done_capacity = (size_t)chunks;
        }
        memset(det->rake_done, 0, (size_t)chunks * sizeof(int));
        det->rake_img = rake->img, det->rake_width = rake->width, det->rake_stride = rake->stride, det->rake_s = rake->s, det->rake_invert = rake->invert;
        det->rake_next = 0, det->rake_floors_left = rows;
        det->rake_deferred = 1;
        pool_run(det->pool, floor_rake_job, &job, rows + 1); /* index 0 rakes ahead (floor_rake_job) */
    }
    else pool_run(pool_for(det, (size_t)lw * lh), floor_row_regions, &job, rows);
    uint32_t all[64] = {0}, n_all = 0;
    for (int ry = 0; ry < rows; ry++)
        for (int k = 0; k < 64; k++) all[k] += det->floor_hist[ry][k], n_all += det->floor_hist[ry][k];
    int frame = n_all ? floor_from(all, n_all, min_contrast, sigmas, cap) : min_contrast;
    /* The boxed cap is for noise across the frame. A wide spread with this many equal neighbours comes from structure,
     * such as the cells of a dense board of small tags, so the ordinary cap holds; the regions follow the frame below. */
    det->limit_half_cap = n_all && frame > min_contrast && !noise_spread(all, n_all);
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
        failed_quad *p = (failed_quad *)realloc(det->failed, cap * sizeof(failed_quad));
        if (p == NULL) return;
        det->failed = p, det->failed_capacity = cap;
    }
    failed_quad *f = &det->failed[det->failed_n++];
    for (int k = 0; k < 4; k++) f->xy[2 * k] = (float)q[k].x, f->xy[2 * k + 1] = (float)q[k].y;
    f->s = s;
}

/* Whether a finer level already rejected this quad: every corner of q within tol pixels of a failed
 * quad's corner, in any cyclic order of the same winding. */
static int failed_before(const napa_detector *det, const vec2 q[4], int s, double tol) {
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

/* A sparsely sampled small outline can retain three box corners while its
 * fourth rough pick lies along an edge or inside the box. Complete that corner
 * from the same component; never read a tag ID or introduce a second fit.
 * Keep the old seed unless the completed quad has the established winding. */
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
    /* Three unique corners imply exactly one absent bit. */
    unsigned absent = 15u ^ seen;
    int corner = 0;
    while (!(absent & (1u << corner))) corner++;
    int oldx = pick[missing][0], oldy = pick[missing][1];
    pick[missing][0] = corner & 1 ? maxx : minx;
    pick[missing][1] = corner & 2 ? maxy : miny;
    for (int i = 0; i < 4; i++) {
        int j = (i + 1) & 3, k = (i + 2) & 3;
        int64_t ax = (int64_t)pick[j][0] - pick[i][0];
        int64_t ay = (int64_t)pick[j][1] - pick[i][1];
        int64_t bx = (int64_t)pick[k][0] - pick[j][0];
        int64_t by = (int64_t)pick[k][1] - pick[j][1];
        if (ax * by - ay * bx <= 0) {
            pick[missing][0] = oldx;
            pick[missing][1] = oldy;
            return 0;
        }
    }
    return 1;
}

static void soft_sample(const image_view *view, const vec2 q[4], float S[NAPA_SOFT_AREA]);
static float standardize(float *a, int n);
static int solve_8x8(double a[8][9], double x[8]);
static double convex_area(const vec2 q[4]);
static double normal_cdf(double x);
static inline double soft_position(int i);

static int tone_prepare(napa_detector *det) {
    if (det->tone_blur != NULL) return 1;
    tone_kernel *t = (tone_kernel *)malloc(NAPA_TONE_SIGMAS * sizeof *t);
    if (t == NULL) return 0;
    for (int b = 0; b < NAPA_TONE_SIGMAS; b++) {
        const double sigma = 0.06 * (b + 1);
        for (int r = 0; r < 30; r++)
            for (int c = 0; c < 10; c++)
                t[b].weights[r][c] = (float)(normal_cdf((soft_position(r) - (c - 1.0)) / sigma) - normal_cdf((soft_position(r) - c) / sigma));
    }
    for (int b = 0; b < NAPA_TONE_SIGMAS; b++) {
        for (int r = 0; r < 30; r++) {
            int first = 0, end = 10;
            while (first < end && t[b].weights[r][first] == 0) first++;
            while (end > first && t[b].weights[r][end - 1] == 0) end--;
            t[b].first[r] = (uint8_t)first, t[b].end[r] = (uint8_t)end;
        }
    }
    det->tone_blur = t;
    return 1;
}

/* Whether one side shows a whole edge: a dark border, its white ring, and a rising step between them, all in frame.
 * Tags on boards, with no white ring, and tags at the frame's edge stop here. */
#ifndef NAPA_TONE_VISIBLE_ROWS
#define NAPA_TONE_VISIBLE_ROWS 8
#endif
static int tone_side_visible(const image_view *view, vec2 a, vec2 b, vec2 center, double *cell, double *nx, double *ny, double *tx, double *ty) {
    enum { MAX_OFFSETS = 1024 };
    const double length = vec_length(b.x - a.x, b.y - a.y);
    if (length < 8) return 0;
    const double c = length / 8;
    if (c > NAPA_TONE_MAX_CELL) return 0;
    const double ex = (b.x - a.x) / length, ey = (b.y - a.y) / length;
    double px = -ey, py = ex;
    if (px * (0.5 * (a.x + b.x) - center.x) + py * (0.5 * (a.y + b.y) - center.y) < 0) px = -px, py = -py;
    /* Every pixel of a long edge says the same thing: a fixed number of samples per cell and a few rows are enough. */
    const double dp = c / 8 > 0.25 ? c / 8 : 0.25;
    const int offsets = (int)floor(2 * 1.3 * c / dp + 1e-6) + 1, full_rows = (int)floor(0.6 * length / 4.5 + 1e-6) + 1;
    const int rows = full_rows < NAPA_TONE_VISIBLE_ROWS ? full_rows : NAPA_TONE_VISIBLE_ROWS;
    const double row_gap = rows == full_rows ? 4.5 : 4.5 * (full_rows - 1) / (rows - 1);
    if (rows < 3 || offsets < 8 || offsets > MAX_OFFSETS) return 0;
    /* The whole measured band must lie inside the frame, whichever samples are read. The band is a rectangle, so its corners decide. */
    const double far_offset = -1.3 * c + 0.25 * floor(2 * 1.3 * c / 0.25 + 1e-6), far_row = 0.2 * length + 4.5 * (full_rows - 1);
    for (int corner = 0; corner < 4; corner++) {
        const double o = corner & 1 ? far_offset : -1.3 * c, d = corner & 2 ? far_row : 0.2 * length, x = a.x + ex * d + px * o, y = a.y + ey * d + py * o;
        if (x < 1 || y < 1 || x > view->w - 2 || y > view->h - 2) return 0;
    }
    double profile[MAX_OFFSETS], xs[MAX_OFFSETS], ys[MAX_OFFSETS], row[MAX_OFFSETS];
    for (int j = 0; j < offsets; j++) profile[j] = 0;
    for (int i = 0; i < rows; i++) {
        const double d = 0.2 * length + row_gap * i;
        for (int j = 0; j < offsets; j++) {
            const double o = -1.3 * c + dp * j, x = a.x + ex * d + px * o, y = a.y + ey * d + py * o;
            if (x < 1 || y < 1 || x > view->w - 2 || y > view->h - 2) return 0;
            xs[j] = x, ys[j] = y;
        }
        sample_at(view, xs, ys, offsets, row);
        for (int j = 0; j < offsets; j++) profile[j] += row[j];
    }
    double white = 0, black = 0;
    int white_n = 0, black_n = 0, peak = -1;
    double best = 0;
    for (int j = 0; j < offsets; j++) {
        profile[j] /= rows;
        const double o = -1.3 * c + dp * j;
        if (o > 0.35 * c && o < 0.9 * c) white += profile[j], white_n++;
        if (o > -0.9 * c && o < -0.35 * c) black += profile[j], black_n++;
    }
    if (!white_n || !black_n) return 0;
    white /= white_n, black /= black_n;
    if (!(white - black > 12)) return 0;
    for (int j = 0; j + 1 < offsets; j++) {
        const double gradient = (profile[j + 1] - profile[j]) / dp, middle = -1.3 * c + dp * (j + 0.5);
        if (fabs(middle) < 0.6 * c && gradient > best) best = gradient, peak = j;
    }
    if (peak < 0) return 0;
    int lo = peak, hi = peak;
    while (lo > 0 && (profile[lo] - profile[lo - 1]) / dp > 0.05 * best) lo--;
    while (hi < offsets - 2 && (profile[hi + 2] - profile[hi + 1]) / dp > 0.05 * best) hi++;
    const double mid = 0.5 * (white + black);
    int crossing = 0;
    for (int j = lo; j <= hi && !crossing; j++) crossing = profile[j] <= mid && mid < profile[j + 1];
    if (!crossing) return 0;
    *cell = c, *nx = px, *ny = py, *tx = ex, *ty = ey;
    return 1;
}

/* How far the sides of a blurred tag have moved, as a fraction of a cell, for blur s in cells and tone curvature k. */
static double tone_side_shift(double s, double k) {
    return -0.00567 + s * (0.09974 + s * (-0.55038 + s * 0.53232)) +
           k * (-0.01674 + s * (0.19018 + s * (0.77825 + s * -0.04047))) + k * k * (-0.02427 + s * (0.44033 + s * -0.77273));
}

/* On a straight tone curve, how far blur pushes a tag's sides outward, in cells, for blur s in cells. */
static double tone_straight_shift(double s) {
    return 0.015747 + s * (-0.166991 + s * (0.386275 + s * 0.339914));
}

/* The tag's picture against its code, blurred separately along each axis and passed through a quadratic tone curve.
 * Returns the residual, and the tone terms through c. */
/* across[r][i] for lattice column i * step: the cells of each row, blurred along it. Sums per column rather
 * than per sample so they vectorize; each still adds its terms in the same order, so the rounding doesn't change. */
static void tone_across(const float cells[10][10], const float (*blur)[10], int step, float across[10][32]) {
    float by_column[10][10];
    for (int r = 0; r < 10; r++)
        for (int k = 0; k < 10; k++) by_column[k][r] = cells[r][k];
    for (int col = 0; col < 30; col += step) {
        float value[10];
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
        float32x4_t v0 = vdupq_n_f32(0), v1 = vdupq_n_f32(0);
        float32x2_t v2 = vdup_n_f32(0);
        for (int k = 0; k < 10; k++) {
            const float weight = blur[col][k];
            const float32x4_t w = vdupq_n_f32(weight);
            v0 = vaddq_f32(v0, vmulq_f32(vld1q_f32(by_column[k]), w));
            v1 = vaddq_f32(v1, vmulq_f32(vld1q_f32(by_column[k] + 4), w));
            v2 = vadd_f32(v2, vmul_f32(vld1_f32(by_column[k] + 8), vdup_n_f32(weight)));
        }
        vst1q_f32(value, v0), vst1q_f32(value + 4, v1), vst1_f32(value + 8, v2);
#else
        memset(value, 0, sizeof value);
        for (int k = 0; k < 10; k++) {
            const float weight = blur[col][k];
            for (int r = 0; r < 10; r++) value[r] += by_column[k][r] * weight;
        }
#endif
        for (int r = 0; r < 10; r++) across[r][col / step] = value[r];
    }
    const int cols = (30 + step - 1) / step;
    if (cols % 4)
        for (int r = 0; r < 10; r++)
            for (int i = cols; i < (cols + 3) / 4 * 4; i++) across[r][i] = 0;
}

static double tone_fit(const float y[NAPA_SOFT_AREA], const float across[10][32], const tone_kernel *kernel, int step, double c[3]) {
    double m[5] = {0, 0, 0, 0, 0}, v[2] = {0, 0}, a[3][4];
    int count = 0;
    const int columns = (30 + step - 1) / step;
    for (int r = 0; r < 30; r += step) {
        float values[32];
        memset(values, 0, sizeof values);
        for (int k = kernel->first[r]; k < kernel->end[r]; k++) {
            const float weight = kernel->weights[r][k];
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
            const float32x4_t w = vdupq_n_f32(weight);
            const float *pk = across[k];
            int i = 0;
            for (; i < columns; i += 4)
                vst1q_f32(values + i, vaddq_f32(vld1q_f32(values + i), vmulq_f32(w, vld1q_f32(pk + i))));
#else
            for (int i = 0; i < columns; i++) values[i] += weight * across[k][i];
#endif
        }
        for (int i = 0; i < columns; i++) {
            const int col = i * step;
            const float value = values[i];
            const double t = 0.5 * value + 0.5, t2 = t * t;
            m[1] += t, m[2] += t2, m[3] += t2 * t, m[4] += t2 * t2;
            v[0] += y[r * 30 + col] * t, v[1] += y[r * 30 + col] * t2;
            count++;
        }
    }
    m[0] = count;
    for (int r = 0; r < 3; r++) for (int q = 0; q < 3; q++) a[r][q] = m[r + q];
    a[0][3] = 0, a[1][3] = v[0], a[2][3] = v[1];
    if (!solve_3x3(a, c)) return HUGE_VAL;
    return count - (c[1] * v[0] + c[2] * v[1]);
}

/* The tag's lattice at every step-th row and column, as read; points of every have-th row and column are already in
 * raw (have 0: none are). */
static void tone_read(const image_view *view, const vec2 q[4], int step, int have, double raw[NAPA_SOFT_AREA]) {
    double H[9], u[30], v[30], value[30];
    int column[30];
    square_to_quad(q, H);
    for (int r = 0; r < 30; r += step) {
        int n = 0;
        for (int c = 0; c < 30; c += step) {
            if (have && r % have == 0 && c % have == 0) continue;
            u[n] = soft_position(c) / 8, v[n] = soft_position(r) / 8, column[n++] = c;
        }
        sample_points(view, H, u, v, n, value); /* the values project and sample_bilinear give, two at a time */
        for (int i = 0; i < n; i++) raw[r * 30 + column[i]] = value[i];
    }
}

/* Every step-th row and column of a read lattice, standardized over those samples. */
static void tone_standardize(const double raw[NAPA_SOFT_AREA], int step, float y[NAPA_SOFT_AREA]) {
    double sum = 0, squares = 0;
    int n = 0;
    for (int r = 0; r < 30; r += step) {
        for (int c = 0; c < 30; c += step) {
            const double v = raw[r * 30 + c];
            y[r * 30 + c] = (float)v, sum += v, squares += v * v, n++;
        }
    }
    const double mean = sum / n, sigma = sqrt(squares / n - mean * mean);
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
    if (step == 1) {
        if (sigma > 1e-6) {
            const float64x2_t mv = vdupq_n_f64(mean), sv = vdupq_n_f64(sigma);
            for (int i = 0; i < NAPA_SOFT_AREA; i += 2) {
                const float32x2_t f = vld1_f32(y + i);
                const float64x2_t d = vdivq_f64(vsubq_f64(vcvt_f64_f32(f), mv), sv);
                vst1_f32(y + i, vcvt_f32_f64(d));
            }
        } else
            for (int i = 0; i < NAPA_SOFT_AREA; i++) y[i] = 0;
        return;
    }
#endif
    for (int r = 0; r < 30; r += step)
        for (int c = 0; c < 30; c += step) y[r * 30 + c] = sigma > 1e-6 ? (float)((y[r * 30 + c] - mean) / sigma) : 0;
}

/* The tag's lattice at every step-th row and column, standardized over those samples. */
static void tone_sample(const image_view *view, const vec2 q[4], int step, float y[NAPA_SOFT_AREA]) {
    double raw[NAPA_SOFT_AREA];
    tone_read(view, q, step, 0, raw);
    tone_standardize(raw, step, y);
}

/* Blur sweep along one axis, keeping the best fit so far. */
static void tone_sweep(const napa_detector *det, const float cells[10][10], const float y[NAPA_SOFT_AREA], int step, int vary_v, int *u, int *v,
                       double *best, double tone[3]) {
    float across[10][32];
    const int was_u = *u, was_v = *v;
    for (int b = 0; b < NAPA_TONE_SIGMAS; b++) {
        const int su = vary_v ? was_u : b, sv = vary_v ? b : was_v;
        const int incumbent = *best != HUGE_VAL && su == *u && sv == *v;
        if ((!vary_v && !incumbent) || b == 0) tone_across(cells, (const float (*)[10])det->tone_blur[su].weights, step, across);
        if (incumbent) continue; /* this pair already produced *best; refitting cannot improve it */
        double c[3];
        const double sse = tone_fit(y, (const float (*)[32])across, &det->tone_blur[sv], step, c);
        if (sse < *best) *best = sse, *u = su, *v = sv, memcpy(tone, c, 3 * sizeof *tone);
    }
}

/* What a decoded tag's own picture says about its blur and the camera's tone curve. */
typedef struct {
    float cells[10][10], picture[NAPA_SOFT_AREA], seen[NAPA_SOFT_AREA]; /* picture: the code blurred to match the tag, from 0 to 1 */
    double seen_at[8];
    double tone[3], fit, curvature, ring_error, blur_u, blur_v, mean_side;
    double cell[4], nx[4], ny[4], tx[4], ty[4];
    int sides_visible, straight_only;
    vec2 center;
} tone_measure;

static void tone_picture(const napa_detector *det, const float cells[10][10], int u, int v, float picture[NAPA_SOFT_AREA]) {
    float across[10][32];
    for (int r = 0; r < 10; r++)
        for (int col = 0; col < 30; col++) {
            float value = 0;
            for (int k = 0; k < 10; k++) value += cells[r][k] * det->tone_blur[u].weights[col][k];
            across[r][col] = value;
        }
    for (int r = 0; r < 30; r++)
        for (int col = 0; col < 30; col++) {
            float value = 0;
            for (int k = 0; k < 10; k++) value += det->tone_blur[v].weights[r][k] * across[k][col];
            picture[r * 30 + col] = 0.5f * value + 0.5f;
        }
}

static int tone_sides_visible(const image_view *view, const vec2 q[4], tone_measure *m) {
    for (int k = 0; k < 4; k++)
        if (!tone_side_visible(view, q[k], q[(k + 1) & 3], m->center, &m->cell[k], &m->nx[k], &m->ny[k], &m->tx[k], &m->ty[k])) return 0;
    return 1;
}

/* Measure a decoded tag's blur along each axis and its tone curve, or 0 if it's too small, sharp or straight-toned to matter.
 * Returns -2 on allocation failure.
 * Size correction alone needs every side's whole edge, which is cheaper to check before the search; alignment doesn't. */
static int tone_measure_tag(napa_detector *det, const image_view *view, const napa_detection *d, double edge_width, int aligning, tone_measure *m) {
    vec2 q[4];
    m->center.x = m->center.y = m->mean_side = 0;
    for (int k = 0; k < 4; k++) q[k].x = d->corners[2 * k], q[k].y = d->corners[2 * k + 1], m->center.x += 0.25 * q[k].x, m->center.y += 0.25 * q[k].y;
    for (int k = 0; k < 4; k++) m->mean_side += 0.25 * vec_length(q[(k + 1) & 3].x - q[k].x, q[(k + 1) & 3].y - q[k].y);
    if (m->mean_side < NAPA_TONE_MIN_SIDE || edge_width < NAPA_TONE_MIN_EDGE_CELLS * m->mean_side / 8 || signed_area(q) <= 0) return 0;
    if (strcmp(det->fam.f->name, "tag36h11") != 0) return 0;
    if (!tone_prepare(det)) return -2;
    const family_layout *L = &det->fam;
    float y[NAPA_SOFT_AREA];
    double raw[NAPA_SOFT_AREA]; /* the lattice is read once: the screen's third of it, then the rest */
    for (int r = 0; r < 10; r++) for (int c = 0; c < 10; c++) m->cells[r][c] = (r == 0 || r == 9 || c == 0 || c == 9) ? 1.0f : -1.0f;
    const uint64_t code = L->f->codes[d->id];
    for (int k = 0; k < 36; k++) m->cells[L->cell[k] / L->grid + 1][L->cell[k] % L->grid + 1] = (code >> (35 - k) & 1) ? 1.0f : -1.0f;
    int u = NAPA_TONE_START, v = NAPA_TONE_START;
    double best = HUGE_VAL, tone[3] = {0, 0, 0};
    /* A few samples and blurs are enough to see that a tone curve is straight, which is most tags. */
    {
        float across[10][32];
        tone_across((const float (*)[10])m->cells, (const float (*)[10])det->tone_blur[NAPA_TONE_START].weights, 3, across);
        tone_read(view, q, 3, 0, raw);
        tone_standardize(raw, 3, y);
        for (int b = 2; b <= 6; b += 2) {
            double c[3];
            const double sse = tone_fit(y, (const float (*)[32])across, &det->tone_blur[b], 3, c);
            if (sse < best) best = sse, memcpy(tone, c, sizeof tone);
        }
    }
    /* A screen reading above the limit means a straight tone, and only wide edges then have a size bias worth measuring. */
    m->straight_only = fabs(tone[1] + tone[2]) > 1e-9 && tone[2] / (tone[1] + tone[2]) > NAPA_TONE_SCREEN_CURVATURE;
    if (m->straight_only && !(edge_width >= NAPA_TONE_STRAIGHT_EDGE_CELLS * m->mean_side / 8)) return 0;
    m->sides_visible = 1;
    if (!aligning && !tone_sides_visible(view, q, m)) return 0;
    tone_read(view, q, 1, 3, raw);
    tone_standardize(raw, 2, y);
    best = HUGE_VAL, u = NAPA_TONE_START, v = NAPA_TONE_START;
    /* If the second sweep keeps u, a third would repeat the first exactly. */
    for (int round = 0, kept_u = u; round < 3 && (round < 2 || u != kept_u); round++) {
        if (round == 1) kept_u = u;
        tone_sweep(det, (const float (*)[10])m->cells, y, 2, !(round & 1), &u, &v, &best, tone);
    }
    /* The search ran on a quarter of the lattice; judge its answer on all of it. */
    tone_standardize(raw, 1, y);
    {
        float across[10][32];
        tone_across((const float (*)[10])m->cells, (const float (*)[10])det->tone_blur[u].weights, 1, across);
        best = tone_fit(y, (const float (*)[32])across, &det->tone_blur[v], 1, tone);
    }
    memcpy(m->tone, tone, sizeof tone);
    m->fit = 1 - best / NAPA_SOFT_AREA;
    const double slope = tone[1] + tone[2];
    m->curvature = fabs(slope) > 1e-9 ? tone[2] / slope : 0;
    m->blur_u = 0.06 * (u + 1), m->blur_v = 0.06 * (v + 1);
    if (aligning) {
        m->sides_visible = tone_sides_visible(view, q, m);
        memcpy(m->seen, y, sizeof m->seen), memcpy(m->seen_at, d->corners, sizeof m->seen_at);
        tone_picture(det, (const float (*)[10])m->cells, u, v, m->picture);
        double ring = 0;
        int ring_n = 0;
        for (int r = 0; r < 30; r++) {
            for (int c = 0; c < 30; c++) {
                if (r > 2 && r < 27 && c > 2 && c < 27) continue;
                const double p = m->picture[r * 30 + c], e = y[r * 30 + c] - (tone[0] + p * (tone[1] + p * tone[2]));
                ring += e * e, ring_n++;
            }
        }
        m->ring_error = sqrt(ring / ring_n);
    }
    return 1;
}

/* Corners with the size bias of blur and tone taken out, or 0 to keep them. */
static int tone_corrected_quad(const napa_detection *d, const tone_measure *m, vec2 out[4]) {
    if (!m->sides_visible || !(m->fit >= NAPA_TONE_MIN_FIT)) return 0;
    const int straight = m->curvature > NAPA_TONE_STRAIGHT_MIN_CURVATURE;
    if (m->curvature > NAPA_TONE_MAX_CURVATURE && !straight) return 0;
    if (straight && !(m->curvature < NAPA_TONE_STRAIGHT_MAX_CURVATURE)) return 0;
    const double mean_cell = m->mean_side / 8;
    /* Uneven blur, as from motion, moves the sides less than the fitted widths predict. */
    const double most = m->blur_u > m->blur_v ? m->blur_u : m->blur_v, least = m->blur_u < m->blur_v ? m->blur_u : m->blur_v;
    const double unevenness = most / least, even = 1.3 / (unevenness * unevenness) < 1 ? 1.3 / (unevenness * unevenness) : 1;
    double lx[4], ly[4];
    int moved = 0;
    for (int k = 0; k < 4; k++) {
        const double s = ((k & 1) ? m->blur_u : m->blur_v) * mean_cell / m->cell[k];
        const double sc = s < 0.6 ? s : 0.6;
        const double shift = s < NAPA_TONE_MIN_BLUR ? 0 : straight ? even * m->cell[k] * tone_straight_shift(sc) : m->cell[k] * tone_side_shift(s, m->curvature);
        moved |= shift != 0;
        lx[k] = d->corners[2 * k] - m->nx[k] * shift, ly[k] = d->corners[2 * k + 1] - m->ny[k] * shift;
    }
    if (!moved) return 0;
    for (int k = 0; k < 4; k++) {
        const int p = (k + 3) & 3;
        const double cross = m->tx[p] * m->ty[k] - m->ty[p] * m->tx[k];
        if (fabs(cross) < 0.2) return 0;
        const double t = ((lx[k] - lx[p]) * m->ty[k] - (ly[k] - ly[p]) * m->tx[k]) / cross;
        out[k].x = lx[p] + t * m->tx[p], out[k].y = ly[p] + t * m->ty[p];
    }
    return 1;
}

/* Pull the corners onto the tag's own blurred, tone-mapped picture, which whole-side fits can't follow under uneven blur.
 * A white ring occupied by neighbours would mislead it, so the ring has to fit the picture. The Jacobian comes once from
 * the sampled picture's slopes, with no further image reads. */
static int tone_aligned_quad(const image_view *view, const napa_detection *d, const tone_measure *m, vec2 out[4]) {
    const double most = m->blur_u > m->blur_v ? m->blur_u : m->blur_v, least = m->blur_u < m->blur_v ? m->blur_u : m->blur_v;
    if (m->straight_only) return 0; /* the size shift alone serves these, and alignment would cost far more */
    if (!(m->ring_error <= NAPA_ALIGN_MAX_RING_ERROR) || !(m->fit >= NAPA_ALIGN_MIN_FIT) || !(m->curvature > -1 && m->curvature < 0.5) ||
        !(most >= NAPA_ALIGN_MIN_BLUR || most >= NAPA_ALIGN_MIN_ANISOTROPY * least)) return 0;
    float t[NAPA_SOFT_AREA], now[NAPA_SOFT_AREA], jacobian[8][NAPA_SOFT_AREA];
    double x[8], origin[8], kept[8];
    for (int i = 0; i < NAPA_SOFT_AREA; i++) {
        const double p = m->picture[i];
        t[i] = (float)(m->tone[0] + p * (m->tone[1] + p * m->tone[2]));
    }
    if (standardize(t, NAPA_SOFT_AREA) <= 1e-6f) return 0;
    for (int k = 0; k < 8; k++) x[k] = origin[k] = kept[k] = d->corners[k];
    const double limit = m->mean_side / 16 > 1 ? m->mean_side / 16 : 1;
    vec2 q[4];
    for (int k = 0; k < 4; k++) q[k].x = x[2 * k], q[k].y = x[2 * k + 1];
    if (memcmp(m->seen_at, d->corners, sizeof m->seen_at) == 0) memcpy(now, m->seen, sizeof now);
    else tone_sample(view, q, 1, now);
    double start = 0;
    for (int i = 0; i < NAPA_SOFT_AREA; i++) start += (double)now[i] * t[i];
    start /= NAPA_SOFT_AREA;
    double best = start, jtj[8][8], trace = 0;
    for (int iter = 0; iter < NAPA_ALIGN_ITERATIONS; iter++) {
        if (iter == 0) {
            /* Slopes of the picture across the lattice, then how each corner slides the lattice under it. */
            const float *g = now;
            double H[9], Hi[9], Hk[9], M[9];
            square_to_quad(q, H);
            Hi[0] = H[4] * H[8] - H[5] * H[7], Hi[1] = H[2] * H[7] - H[1] * H[8], Hi[2] = H[1] * H[5] - H[2] * H[4];
            Hi[3] = H[5] * H[6] - H[3] * H[8], Hi[4] = H[0] * H[8] - H[2] * H[6], Hi[5] = H[2] * H[3] - H[0] * H[5];
            Hi[6] = H[3] * H[7] - H[4] * H[6], Hi[7] = H[1] * H[6] - H[0] * H[7], Hi[8] = H[0] * H[4] - H[1] * H[3];
            float gu[NAPA_SOFT_AREA], gv[NAPA_SOFT_AREA];
            for (int r = 0; r < 30; r++)
                for (int c = 0; c < 30; c++) {
                    const int i = r * 30 + c, cl = c > 0 ? c - 1 : c, cr = c < 29 ? c + 1 : c, ru = r > 0 ? r - 1 : r, rd = r < 29 ? r + 1 : r;
                    gu[i] = (g[r * 30 + cr] - g[r * 30 + cl]) * 24.0f / (cr - cl);
                    gv[i] = (g[rd * 30 + c] - g[ru * 30 + c]) * 24.0f / (rd - ru);
                }
            for (int k = 0; k < 8; k++) {
                double *c = k & 1 ? &q[k / 2].y : &q[k / 2].x;
                const double was = *c;
                *c = was + 0.25;
                square_to_quad(q, Hk);
                *c = was;
                for (int r = 0; r < 3; r++)
                    for (int cc = 0; cc < 3; cc++) M[3 * r + cc] = Hi[3 * r] * Hk[cc] + Hi[3 * r + 1] * Hk[3 + cc] + Hi[3 * r + 2] * Hk[6 + cc];
                for (int r = 0; r < 30; r++)
                    for (int cc = 0; cc < 30; cc++) {
                        const double u = soft_position(cc) / 8, v = soft_position(r) / 8;
                        const vec2 p = project(M, u, v);
                        jacobian[k][r * 30 + cc] = (float)((gu[r * 30 + cc] * (p.x - u) + gv[r * 30 + cc] * (p.y - v)) / 0.25);
                    }
            }
            for (int r = 0; r < 8; r++) {
                for (int c = r; c < 8; c++) {
                    double v = 0;
                    for (int i = 0; i < NAPA_SOFT_AREA; i++) v += (double)jacobian[r][i] * jacobian[c][i];
                    jtj[r][c] = jtj[c][r] = v;
                }
                trace += jtj[r][r];
            }
        }
        double a[8][9], step[8];
        for (int r = 0; r < 8; r++) {
            for (int c = 0; c < 8; c++) a[r][c] = jtj[r][c];
            double v = 0;
            for (int i = 0; i < NAPA_SOFT_AREA; i++) v += (double)jacobian[r][i] * (t[i] - now[i]);
            a[r][8] = v;
        }
        for (int r = 0; r < 8; r++) a[r][r] += 1e-2 * trace / 8;
        if (!solve_8x8(a, step)) break;
        for (int k = 0; k < 8; k++) x[k] += step[k];
        for (int k = 0; k < 4; k++) {
            const double dx = x[2 * k] - origin[2 * k], dy = x[2 * k + 1] - origin[2 * k + 1], len = vec_length(dx, dy);
            if (len > limit) x[2 * k] = origin[2 * k] + dx * limit / len, x[2 * k + 1] = origin[2 * k + 1] + dy * limit / len;
        }
        for (int k = 0; k < 4; k++) q[k].x = x[2 * k], q[k].y = x[2 * k + 1];
        tone_sample(view, q, 1, now);
        double value = 0;
        for (int i = 0; i < NAPA_SOFT_AREA; i++) value += (double)now[i] * t[i];
        value /= NAPA_SOFT_AREA;
        if (value > best) best = value, memcpy(kept, x, sizeof kept);
    }
    if (!(best - start >= NAPA_ALIGN_MIN_GAIN)) return 0;
    for (int k = 0; k < 4; k++) out[k].x = kept[2 * k], out[k].y = kept[2 * k + 1];
    return signed_area(out) > 0 && convex_area(out) > 0;
}

/* Decoding in linear light needs the tag's contrast to survive the table, or the attempt only costs a second pass. */
static int linear_contrast_enough(const napa_detector *det, const edge_levels *lv, const napa_params *params) {
    const int black = lv->black < 0 ? 0 : lv->black > 255 ? 255 : (int)(lv->black + 0.5), white = lv->white < 0 ? 0 : lv->white > 255 ? 255 : (int)(lv->white + 0.5);
    return (double)det->linearize[white] - det->linearize[black] >= NAPA_LINEAR_MIN_CONTRAST * params->min_contrast;
}

/* The frame halved down (rows averaged in pairs) or across (columns in pairs) into det->shrunk; an odd last row or
 * column stands alone. Returns 0, or -2 when out of memory. */
static int halve_frame(napa_detector *det, const uint8_t *img, int width, int height, int stride, int across, int *ow,
                       int *oh) {
    const int w = across ? (width + 1) / 2 : width, h = across ? height : (height + 1) / 2;
    if ((size_t)w * h > det->shrunk_capacity) {
        uint8_t *p = (uint8_t *)realloc(det->shrunk, (size_t)w * h);
        if (p == NULL) return -2;
        det->shrunk = p, det->shrunk_capacity = (size_t)w * h;
    }
    for (int r = 0; r < h; r++) {
        uint8_t *dst = det->shrunk + (size_t)r * w;
        if (across) {
            const uint8_t *a = img + (size_t)r * stride;
            const int pairs = width / 2;
            for (int i = 0; i < pairs; i++) dst[i] = (uint8_t)((a[2 * i] + a[2 * i + 1] + 1) >> 1);
            if (width & 1) dst[pairs] = a[width - 1];
        } else {
            const uint8_t *a = img + (size_t)(2 * r) * stride, *b = 2 * r + 1 < height ? a + stride : a;
            for (int x = 0; x < width; x++) dst[x] = (uint8_t)((a[x] + b[x] + 1) >> 1);
        }
    }
    *ow = w, *oh = h;
    return 0;
}

/* A dark straight path to the window edge proves the connected component
 * will be rejected. Check the far endpoint before walking the path. */
static int dark_path_to_edge(const uint8_t *seed, int step, int length, int flip, int threshold) {
    if ((seed[(int64_t)length * step] ^ flip) >= threshold) return 0;
    for (int i = 1; i < length; i++)
        if ((seed[(int64_t)i * step] ^ flip) >= threshold) return 0;
    return 1;
}

/* A tag only a little bigger than the finest level's sampling can come apart there: its thin black border falls
 * between samples, and the candidate is a fragment of the tag, whose quad fits nothing that reads. Sampling every
 * pixel keeps the border whole. So when a small candidate's code doesn't read, regrow it at full resolution: threshold
 * a window around it at the window's own midpoint, follow the dark pixels connected to the fragment, and take that
 * component's extremes along the 16 directions. Returns 0 when it can't: no contrast, no dark pixel at the fragment,
 * or a component reaching the window's edge (merged with its surroundings, which a tag's quiet zone prevents).
 * Returns -2 on allocation failure. */
#define NAPA_REGROW_MAX_PX 28.0 /* the largest candidate regrown, in pixels: bigger tags keep their border at the finest level */
#define NAPA_REGROW_WINDOW 128  /* the largest window side */
/* Regrowths a pass may make. A frame needs a few to a few dozen; a 4K frame of tiny unreadable shapes can raise
 * thousands, at a few microseconds each, and the budget keeps that from multiplying its time. */
#define NAPA_REGROW_BUDGET 32

static int regrow_small(napa_detector *det, const image_view *view, const vec2 rough[4], double side, int min_contrast,
                        component *c, int *ox, int *oy) {
    if (det->regrow_left <= 0) return 0;
    det->regrow_left--;
    if (det->regrow_stack == NULL) {
        det->regrow_stack = (int32_t *)malloc(sizeof(int32_t) * NAPA_REGROW_WINDOW * NAPA_REGROW_WINDOW);
        det->regrow_mark = (uint16_t *)calloc(NAPA_REGROW_WINDOW * NAPA_REGROW_WINDOW, sizeof(uint16_t));
        if (det->regrow_stack == NULL || det->regrow_mark == NULL) {
            free(det->regrow_stack), free(det->regrow_mark);
            det->regrow_stack = NULL, det->regrow_mark = NULL;
            return -2;
        }
    }
    double cx = 0, cy = 0;
    for (int k = 0; k < 4; k++) cx += 0.25 * rough[k].x, cy += 0.25 * rough[k].y;
    const int r = (int)(1.3 * side + 6.0);
    int x0 = (int)cx - r, y0 = (int)cy - r, x1 = (int)cx + r + 1, y1 = (int)cy + r + 1;
    x0 = x0 < 0 ? 0 : x0, y0 = y0 < 0 ? 0 : y0;
    x1 = x1 > view->w ? view->w : x1, y1 = y1 > view->h ? view->h : y1;
    const int w = x1 - x0, h = y1 - y0;
    if (w < 8 || h < 8 || w > NAPA_REGROW_WINDOW || h > NAPA_REGROW_WINDOW) return 0;
    const uint8_t *base = view->p + (size_t)y0 * view->stride + x0;
    const int flip = view->invert ? 255 : 0; /* reversed families are read inverted */
    int lo = 255, hi = 0;
    for (int y = 0; y < h; y += 2) { /* every other row and column: a tag's border and quiet zone are wider */
        const uint8_t *row = base + (size_t)y * view->stride;
        for (int x = 0; x < w; x += 2) {
            const int v = row[x] ^ flip;
            lo = v < lo ? v : lo, hi = v > hi ? v : hi;
        }
    }
    if (hi - lo < min_contrast) return 0;
    const int t = (lo + hi + 1) >> 1;
    uint16_t *mark = det->regrow_mark;
    int32_t *stack = det->regrow_stack;
    if (++det->regrow_stamp == 0) { /* the stamp wrapped: clear the old marks */
        memset(mark, 0, sizeof(uint16_t) * NAPA_REGROW_WINDOW * NAPA_REGROW_WINDOW);
        det->regrow_stamp = 1;
    }
    const uint16_t stamp = det->regrow_stamp;
    int seed = -1;
    for (int k = 0; k < 4 && seed < 0; k++) { /* the rough corners are dark samples of the fragment */
        const int sx = (int)floor(rough[k].x + 0.5) - x0, sy = (int)floor(rough[k].y + 0.5) - y0;
        for (int dy = -1; dy <= 1 && seed < 0; dy++)
            for (int dx = -1; dx <= 1 && seed < 0; dx++) {
                const int x = sx + dx, y = sy + dy;
                if (x >= 0 && y >= 0 && x < w && y < h && (base[(size_t)y * view->stride + x] ^ flip) < t) seed = y * w + x;
            }
    }
    if (seed < 0) return 0;
    /* Reserve the flood-fill budget for components that can close inside
     * the window. Bound these cheaper exclusions separately as noisy frames
     * can have thousands of fragments connected to the background. */
    if (det->regrow_screens > 0) {
        int x = seed % w, y = seed / w;
        const uint8_t *p = base + (size_t)y * view->stride + x;
        if (dark_path_to_edge(p, -1, x, flip, t) || dark_path_to_edge(p, 1, w - 1 - x, flip, t) ||
            dark_path_to_edge(p, -view->stride, y, flip, t) ||
            dark_path_to_edge(p, view->stride, h - 1 - y, flip, t)) {
            det->regrow_screens--;
            det->regrow_left++;
            return 0;
        }
    }
    c->boxed_outline = 0;
    c->count = 0;
    c->minx = c->miny = 1 << 30, c->maxx = c->maxy = -1;
    c->has_extrema = 0;
    int top = 0;
    stack[top++] = seed, mark[seed] = stamp;
    while (top) {
        const int i = stack[--top], x = i % w, y = i / w;
        if (x == 0 || y == 0 || x == w - 1 || y == h - 1) return 0;
        c->count++;
        c->minx = x < c->minx ? x : c->minx, c->maxx = x > c->maxx ? x : c->maxx;
        c->miny = y < c->miny ? y : c->miny, c->maxy = y > c->maxy ? y : c->maxy;
        update_extrema(c, y, x, x, y, x, x, 0);
        for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++) {
                const int j = i + dy * w + dx; /* in the window: x and y aren't on its edge */
                if (mark[j] != stamp && (base[(size_t)(y + dy) * view->stride + x + dx] ^ flip) < t) mark[j] = stamp, stack[top++] = j;
            }
    }
    *ox = x0, *oy = y0;
    return 1;
}

#if defined(NAPA_SSSE3_DISPATCH) && !defined(_MSC_VER)
#define NAPA_ROUGH_SSSE3 1
#endif
#if defined(NAPA_ROUGH_SSSE3) || (defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD))
/* Initial maximum-area quad for boxes up to 128 samples on each axis.
 * Coordinate differences fit signed bytes and each cross product difference
 * fits a signed halfword. Keep the first maximum in the scalar search order. */
#ifdef NAPA_ROUGH_SSSE3
__attribute__((target("ssse3")))
#endif
static void small_quad_indices(const component *comp, int idx[4]) {
    /* The 70 ordered choices of four of eight extremes, padded with the last choice. */
    static const uint8_t quads[9][4][8] = {
        {{0, 0, 0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1, 1, 1, 1}, {2, 2, 2, 2, 2, 3, 3, 3}, {3, 4, 5, 6, 7, 4, 5, 6}},
        {{0, 0, 0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1, 1, 1, 2}, {3, 4, 4, 4, 5, 5, 6, 3}, {7, 5, 6, 7, 6, 7, 7, 4}},
        {{0, 0, 0, 0, 0, 0, 0, 0}, {2, 2, 2, 2, 2, 2, 2, 2}, {3, 3, 3, 4, 4, 4, 5, 5}, {5, 6, 7, 5, 6, 7, 6, 7}},
        {{0, 0, 0, 0, 0, 0, 0, 0}, {2, 3, 3, 3, 3, 3, 3, 4}, {6, 4, 4, 4, 5, 5, 6, 5}, {7, 5, 6, 7, 6, 7, 7, 6}},
        {{0, 0, 0, 1, 1, 1, 1, 1}, {4, 4, 5, 2, 2, 2, 2, 2}, {5, 6, 6, 3, 3, 3, 3, 4}, {7, 7, 7, 4, 5, 6, 7, 5}},
        {{1, 1, 1, 1, 1, 1, 1, 1}, {2, 2, 2, 2, 2, 3, 3, 3}, {4, 4, 5, 5, 6, 4, 4, 4}, {6, 7, 6, 7, 7, 5, 6, 7}},
        {{1, 1, 1, 1, 1, 1, 1, 2}, {3, 3, 3, 4, 4, 4, 5, 3}, {5, 5, 6, 5, 5, 6, 6, 4}, {6, 7, 7, 6, 7, 7, 7, 5}},
        {{2, 2, 2, 2, 2, 2, 2, 2}, {3, 3, 3, 3, 3, 4, 4, 4}, {4, 4, 5, 5, 6, 5, 5, 6}, {6, 7, 6, 7, 7, 6, 7, 7}},
        {{2, 3, 3, 3, 3, 4, 4, 4}, {5, 4, 4, 4, 5, 5, 5, 5}, {6, 5, 5, 6, 6, 6, 6, 6}, {7, 6, 7, 7, 7, 7, 7, 7}},
    };
#ifdef NAPA_ROUGH_SSSE3
    const uint16_t (*e)[2] = comp->ext;
    const __m128i select = _mm_setr_epi8(0, 2, 8, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    __m128i p0 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)e), select);
    __m128i p1 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(e + 4)), select);
    __m128i p2 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(e + 8)), select);
    __m128i p3 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(e + 12)), select);
    __m128i xy = _mm_unpacklo_epi64(_mm_unpacklo_epi32(p0, p1), _mm_unpacklo_epi32(p2, p3));
    static const uint8_t shuf[9][4][16] = {
        {{0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1}, {3,2,3,2,3,2,3,2,3,2,3,2,3,2,3,2}, {4,5,4,5,4,5,4,5,4,5,6,7,6,7,6,7}, {7,6,9,8,11,10,13,12,15,14,9,8,11,10,13,12}},
        {{0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1}, {3,2,3,2,3,2,3,2,3,2,3,2,3,2,5,4}, {6,7,8,9,8,9,8,9,10,11,10,11,12,13,6,7}, {15,14,11,10,13,12,15,14,13,12,15,14,15,14,9,8}},
        {{0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1}, {5,4,5,4,5,4,5,4,5,4,5,4,5,4,5,4}, {6,7,6,7,6,7,8,9,8,9,8,9,10,11,10,11}, {11,10,13,12,15,14,11,10,13,12,15,14,13,12,15,14}},
        {{0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1}, {5,4,7,6,7,6,7,6,7,6,7,6,7,6,9,8}, {12,13,8,9,8,9,8,9,10,11,10,11,12,13,10,11}, {15,14,11,10,13,12,15,14,13,12,15,14,15,14,13,12}},
        {{0,1,0,1,0,1,2,3,2,3,2,3,2,3,2,3}, {9,8,9,8,11,10,5,4,5,4,5,4,5,4,5,4}, {10,11,12,13,12,13,6,7,6,7,6,7,6,7,8,9}, {15,14,15,14,15,14,9,8,11,10,13,12,15,14,11,10}},
        {{2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3}, {5,4,5,4,5,4,5,4,5,4,7,6,7,6,7,6}, {8,9,8,9,10,11,10,11,12,13,8,9,8,9,8,9}, {13,12,15,14,13,12,15,14,15,14,11,10,13,12,15,14}},
        {{2,3,2,3,2,3,2,3,2,3,2,3,2,3,4,5}, {7,6,7,6,7,6,9,8,9,8,9,8,11,10,7,6}, {10,11,10,11,12,13,10,11,10,11,12,13,12,13,8,9}, {13,12,15,14,15,14,13,12,15,14,15,14,15,14,11,10}},
        {{4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5}, {7,6,7,6,7,6,7,6,7,6,9,8,9,8,9,8}, {8,9,8,9,10,11,10,11,12,13,10,11,10,11,12,13}, {13,12,15,14,13,12,15,14,15,14,13,12,15,14,15,14}},
        {{4,5,6,7,6,7,6,7,6,7,8,9,8,9,8,9}, {11,10,9,8,9,8,9,8,11,10,11,10,11,10,11,10}, {12,13,10,11,10,11,12,13,12,13,12,13,12,13,12,13}, {15,14,13,12,15,14,15,14,15,14,15,14,15,14,15,14}}
    };
    const __m128i sign = _mm_set1_epi16(-255); /* signed byte multipliers +1, -1 */
    __m128i best = _mm_set1_epi16(-1), at = _mm_setzero_si128();
    __m128i lanes = _mm_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7);
    for (int group = 0; group < 9; group++) {
        __m128i v[4];
        for (int j = 0; j < 4; j++)
            v[j] = _mm_shuffle_epi8(xy, _mm_loadu_si128((const __m128i *)shuf[group][j]));
        /* (ac.x, -ac.y) dot (bd.y, bd.x). PMADDUBSW accepts unsigned
         * magnitudes times signed bytes. Twice the box area fits int16_t. */
        __m128i ac = _mm_sign_epi8(_mm_sub_epi8(v[2], v[0]), sign);
        __m128i bd = _mm_sub_epi8(v[3], v[1]);
        __m128i area = _mm_maddubs_epi16(_mm_abs_epi8(ac), _mm_sign_epi8(bd, ac));
        at = sse2_select(_mm_cmpgt_epi16(area, best), lanes, at);
        best = _mm_max_epi16(best, area);
        lanes = _mm_add_epi16(lanes, _mm_set1_epi16(8));
    }
    __m128i peak = _mm_max_epi16(best, _mm_shuffle_epi32(best, _MM_SHUFFLE(1, 0, 3, 2)));
    peak = _mm_max_epi16(peak, _mm_shuffle_epi32(peak, _MM_SHUFFLE(2, 3, 0, 1)));
    peak = _mm_max_epi16(peak, _mm_shufflelo_epi16(peak, _MM_SHUFFLE(2, 3, 0, 1)));
    __m128i tied = _mm_cmpeq_epi16(best, _mm_set1_epi16((short)_mm_extract_epi16(peak, 0)));
    at = sse2_select(tied, at, _mm_set1_epi16(127));
    at = _mm_min_epi16(at, _mm_srli_si128(at, 8));
    at = _mm_min_epi16(at, _mm_srli_si128(at, 4));
    at = _mm_min_epi16(at, _mm_srli_si128(at, 2));
    int first = _mm_extract_epi16(at, 0);
    for (int j = 0; j < 4; j++) idx[j] = 2 * quads[first / 8][j][first % 8];
#else
    uint16x8x4_t even = vld4q_u16(&comp->ext[0][0]);
    uint8x8_t x = vmovn_u16(even.val[0]), y = vmovn_u16(even.val[1]);
    const uint8x16_t xy = vcombine_u8(x, y);
    static const uint8_t lanes[8] = {0,1,2,3,4,5,6,7};
    uint8x8_t index = vld1_u8(lanes), best_index = index;
    int16x8_t best = vdupq_n_s16(-1);
    for (int group = 0; group < 9; group++) {
        uint8x16_t p[4];
        for (int j = 0; j < 4; j++) {
            uint8x8_t t = vld1_u8(quads[group][j]);
            p[j] = vqtbl1q_u8(xy, vcombine_u8(t, vadd_u8(t, vdup_n_u8(8))));
        }
        int8x16_t ac = vreinterpretq_s8_u8(vsubq_u8(p[2], p[0]));
        int8x16_t bd = vreinterpretq_s8_u8(vsubq_u8(p[3], p[1]));
        int16x8_t area = vmlsl_s8(vmull_s8(vget_low_s8(ac), vget_high_s8(bd)), vget_high_s8(ac), vget_low_s8(bd));
        best_index = vbsl_u8(vmovn_u16(vcgtq_s16(area, best)), index, best_index);
        best = vmaxq_s16(area, best);
        index = vadd_u8(index, vdup_n_u8(8));
    }
    uint8x8_t tied = vmovn_u16(vceqq_s16(best, vdupq_n_s16(vmaxvq_s16(best))));
    unsigned at = vminv_u8(vorr_u8(vmvn_u8(tied), best_index));
    for (int j = 0; j < 4; j++) idx[j] = 2 * quads[at / 8][j][at % 8];
#endif
}
#endif

/* The rough quad of a candidate blob, from its extreme points; shared by the candidate loop and its threaded
 * pre-pass, so both compute it the same way. */
static NAPA_NOINLINE void rough_pick(const component *comp, int undersized_whole, int pick[4][2]) {
    /* Rough quad: of the extreme points (in clockwise angular order), the four that span the
     * largest quadrilateral. Start from the best of the eight axis and diagonal extremes, then
     * let each vertex move to any of the 16 extremes between its neighbours while the area
     * grows: axis or diagonal extremes alone slide along a side near 22 and 67 degrees. */
    /* Twice the area (positive, as the extremes run clockwise with y down) is the sum of
     * cross(p[t], p[t + 1]), so moving vertex v to point m changes it by a term linear in m:
     * cross(m, next - prev). Each move is one dot product. */
    const uint16_t (*E)[2] = comp->ext;
    /* These extremes already form the bounding rectangle, the largest
     * possible quad. The first maximum in the ordered search starts 0,2,4;
     * its fourth extreme then has to be the top left corner. */
    const int x0 = comp->minx, x1 = comp->maxx, y0 = comp->miny, y1 = comp->maxy;
    if (x0 < x1 && y0 < y1 &&
        E[0][0] == x1 && E[0][1] == y0 && E[2][0] == x1 && E[2][1] == y1 &&
        E[4][0] == x0 && E[4][1] == y1 && E[8][0] == x0 && E[8][1] == y0) {
        pick[0][0] = x1, pick[0][1] = y0;
        pick[1][0] = x1, pick[1][1] = y1;
        pick[2][0] = x0, pick[2][1] = y1;
        pick[3][0] = x0, pick[3][1] = y0;
        return;
    }
    int idx[4] = {0, 4, 8, 12};
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
    if (x1 - x0 <= 127 && y1 - y0 <= 127) small_quad_indices(comp, idx);
    else
#elif defined(NAPA_ROUGH_SSSE3)
    if (x1 - x0 <= 127 && y1 - y0 <= 127 && __builtin_cpu_supports("ssse3")) small_quad_indices(comp, idx);
    else
#endif
    {
    int64_t best2 = -1; /* twice the area: (p2 - p0) x (p3 - p1) */
#if defined(__aarch64__) && !defined(NAPA_NO_SIMD)
    /* The same 70 quads in the same order, written out: with constant indices the A76 keeps the extremes in registers
     * instead of reloading them for every quad. */
#define ROUGH_AREA(i, j, k, l)                                                                                         \
    do {                                                                                                               \
        const int64_t a2 = (int64_t)(E[k][0] - E[i][0]) * (E[l][1] - E[j][1]) -                                        \
                           (int64_t)(E[k][1] - E[i][1]) * (E[l][0] - E[j][0]);                                         \
        if (a2 > best2) best2 = a2, idx[0] = i, idx[1] = j, idx[2] = k, idx[3] = l;                                    \
    } while (0)
    ROUGH_AREA(0, 2, 4, 6); ROUGH_AREA(0, 2, 4, 8); ROUGH_AREA(0, 2, 4, 10); ROUGH_AREA(0, 2, 4, 12);
    ROUGH_AREA(0, 2, 4, 14); ROUGH_AREA(0, 2, 6, 8); ROUGH_AREA(0, 2, 6, 10); ROUGH_AREA(0, 2, 6, 12);
    ROUGH_AREA(0, 2, 6, 14); ROUGH_AREA(0, 2, 8, 10); ROUGH_AREA(0, 2, 8, 12); ROUGH_AREA(0, 2, 8, 14);
    ROUGH_AREA(0, 2, 10, 12); ROUGH_AREA(0, 2, 10, 14); ROUGH_AREA(0, 2, 12, 14); ROUGH_AREA(0, 4, 6, 8);
    ROUGH_AREA(0, 4, 6, 10); ROUGH_AREA(0, 4, 6, 12); ROUGH_AREA(0, 4, 6, 14); ROUGH_AREA(0, 4, 8, 10);
    ROUGH_AREA(0, 4, 8, 12); ROUGH_AREA(0, 4, 8, 14); ROUGH_AREA(0, 4, 10, 12); ROUGH_AREA(0, 4, 10, 14);
    ROUGH_AREA(0, 4, 12, 14); ROUGH_AREA(0, 6, 8, 10); ROUGH_AREA(0, 6, 8, 12); ROUGH_AREA(0, 6, 8, 14);
    ROUGH_AREA(0, 6, 10, 12); ROUGH_AREA(0, 6, 10, 14); ROUGH_AREA(0, 6, 12, 14); ROUGH_AREA(0, 8, 10, 12);
    ROUGH_AREA(0, 8, 10, 14); ROUGH_AREA(0, 8, 12, 14); ROUGH_AREA(0, 10, 12, 14); ROUGH_AREA(2, 4, 6, 8);
    ROUGH_AREA(2, 4, 6, 10); ROUGH_AREA(2, 4, 6, 12); ROUGH_AREA(2, 4, 6, 14); ROUGH_AREA(2, 4, 8, 10);
    ROUGH_AREA(2, 4, 8, 12); ROUGH_AREA(2, 4, 8, 14); ROUGH_AREA(2, 4, 10, 12); ROUGH_AREA(2, 4, 10, 14);
    ROUGH_AREA(2, 4, 12, 14); ROUGH_AREA(2, 6, 8, 10); ROUGH_AREA(2, 6, 8, 12); ROUGH_AREA(2, 6, 8, 14);
    ROUGH_AREA(2, 6, 10, 12); ROUGH_AREA(2, 6, 10, 14); ROUGH_AREA(2, 6, 12, 14); ROUGH_AREA(2, 8, 10, 12);
    ROUGH_AREA(2, 8, 10, 14); ROUGH_AREA(2, 8, 12, 14); ROUGH_AREA(2, 10, 12, 14); ROUGH_AREA(4, 6, 8, 10);
    ROUGH_AREA(4, 6, 8, 12); ROUGH_AREA(4, 6, 8, 14); ROUGH_AREA(4, 6, 10, 12); ROUGH_AREA(4, 6, 10, 14);
    ROUGH_AREA(4, 6, 12, 14); ROUGH_AREA(4, 8, 10, 12); ROUGH_AREA(4, 8, 10, 14); ROUGH_AREA(4, 8, 12, 14);
    ROUGH_AREA(4, 10, 12, 14); ROUGH_AREA(6, 8, 10, 12); ROUGH_AREA(6, 8, 10, 14); ROUGH_AREA(6, 8, 12, 14);
    ROUGH_AREA(6, 10, 12, 14); ROUGH_AREA(8, 10, 12, 14);
#undef ROUGH_AREA
#elif defined(NAPA_NO_SIMD) && (defined(__x86_64__) || defined(_M_X64))
    (void)best2;
    int32_t ex[8], ey[8];
    for (int p = 0; p < 8; p++) ex[p] = E[2 * p][0], ey[p] = E[2 * p][1];
    /* Coordinates fit below NAPA_MAX_SIDE (30000), so |2 * area| <= 2 * 30000^2 < INT32_MAX. */
    int32_t best32 = -1;
    int best_pack = 0;
    for (int i = 0; i < 5; i++) {
        const int32_t xi = ex[i], yi = ey[i];
        for (int j = i + 1; j < 6; j++) {
            const int32_t xj = ex[j], yj = ey[j];
            const int ij = (i << 12) | (j << 8);
            for (int k = j + 1; k < 7; k++) {
                const int32_t dx_ik = ex[k] - xi, dy_ik = ey[k] - yi;
                const int ijk = ij | (k << 4);
                for (int l = k + 1; l < 8; l++) {
                    const int32_t a2 = dx_ik * (ey[l] - yj) - dy_ik * (ex[l] - xj);
                    if (a2 > best32) best32 = a2, best_pack = ijk | l;
                }
            }
        }
    }
    if (best32 >= 0) {
        idx[0] = ((best_pack >> 12) & 7) * 2;
        idx[1] = ((best_pack >> 8) & 7) * 2;
        idx[2] = ((best_pack >> 4) & 7) * 2;
        idx[3] = (best_pack & 7) * 2;
    }
#else
    for (int i = 0; i < 10; i += 2) {
        for (int j = i + 2; j < 12; j += 2) {
            for (int k = j + 2; k < 14; k += 2) {
                for (int l = k + 2; l < 16; l += 2) {
                    int64_t a2 = (int64_t)(E[k][0] - E[i][0]) * (E[l][1] - E[j][1]) -
                                 (int64_t)(E[k][1] - E[i][1]) * (E[l][0] - E[j][0]);
                    if (a2 > best2) best2 = a2, idx[0] = i, idx[1] = j, idx[2] = k, idx[3] = l;
                }
            }
        }
    }
#endif
    }
    for (int moved = 1, sweep = 0; moved && sweep < 4; sweep++) {
        moved = 0;
        for (int v = 0; v < 4; v++) {
            int pv = idx[(v + 3) & 3], nv = idx[(v + 1) & 3];
            int ex = E[nv][0] - E[pv][0], ey = E[nv][1] - E[pv][1];
            int64_t cur = (int64_t)E[idx[v]][0] * ey - (int64_t)E[idx[v]][1] * ex;
            for (int m = (pv + 1) & 15; m != nv; m = (m + 1) & 15) {
                int64_t gain = (int64_t)E[m][0] * ey - (int64_t)E[m][1] * ex;
                if (gain > cur) cur = gain, idx[v] = m, moved = 1;
            }
        }
    }
    for (int t = 0; t < 4; t++) pick[t][0] = E[idx[t]][0], pick[t][1] = E[idx[t]][1];
    if (undersized_whole) complete_small_outline(pick, comp->minx, comp->maxx, comp->miny, comp->maxy);
}

/* A rough quad's corners in pixels. */
static NAPA_NOINLINE void rough_corners(int pick[4][2], int s, double sx, double sy, double offx, double offy,
                                        vec2 rough[4]) {
    for (int k = 0; k < 4; k++) {
        rough[k].x = pick[k][0] * (double)s * sx + offx;
        rough[k].y = pick[k][1] * (double)s * sy + offy;
    }
}

/* A maximum-area inscribed quad can slide a corner along a long side, leaving
 * another component extremum beyond the short side's outward fit window. After
 * that fit fails, restore the nearest endpoint from the retained support point.
 * Bound the replacement by the fitter's existing movement limit and keep convex winding. */
static int restore_rough_corner(const component *comp, int pick[4][2], double step_x, double step_y,
                                double outward, double move_limit) {
    double most = outward;
    int corner = -1, extreme = -1;
    for (int k = 0; k < 4; k++) {
        int next = (k + 1) & 3;
        double ex = (pick[next][0] - pick[k][0]) * step_x;
        double ey = (pick[next][1] - pick[k][1]) * step_y;
        double len = vec_length(ex, ey);
        if (!(len > 0)) return 0;
        for (int j = 0; j < 16; j++) {
            double x = (comp->ext[j][0] - pick[k][0]) * step_x;
            double y = (comp->ext[j][1] - pick[k][1]) * step_y;
            double outside = (x * ey - y * ex) / len;
            if (outside > most) {
                most = outside;
                corner = x * x + y * y < (x - ex) * (x - ex) + (y - ey) * (y - ey) ? k : next;
                extreme = j;
            }
        }
    }
    if (corner < 0) return 0;
    int oldx = pick[corner][0], oldy = pick[corner][1];
    if (fabs((comp->ext[extreme][0] - oldx) * step_x) +
        fabs((comp->ext[extreme][1] - oldy) * step_y) > move_limit) return 0;
    pick[corner][0] = comp->ext[extreme][0], pick[corner][1] = comp->ext[extreme][1];
    for (int k = 0; k < 4; k++) {
        int j = (k + 1) & 3, n = (k + 2) & 3;
        int64_t ax = (int64_t)pick[j][0] - pick[k][0], ay = (int64_t)pick[j][1] - pick[k][1];
        int64_t bx = (int64_t)pick[n][0] - pick[j][0], by = (int64_t)pick[n][1] - pick[j][1];
        if (ax * by - ay * bx <= 0) {
            pick[corner][0] = oldx, pick[corner][1] = oldy;
            return 0;
        }
    }
    return 1;
}

/* Sparse paired border samples, before the expensive edge profiles: whether the rough quad (grown by `grow`) has a
 * quiet zone brighter than its border on three sides, and over all four on average when `strict`. */
static NAPA_NOINLINE int quiet_zone_passes(const image_view *view, const vec2 rough[4], double grow, double cells,
                                           int min_contrast, int strict, int shadow) {
    vec2 q[4];
    double H[9];
    grow_quad(rough, grow, q);
    square_to_quad(q, H);
    if (cells == 8) {
        /* The same two contrasts per side, projected together to share the
         * homography and to issue independent image loads in one batch. */
        static const double u[16] = {.25,.25,.75,.75, 1.0625,.9375,1.0625,.9375,
                                     .25,.25,.75,.75, -.0625,.0625,-.0625,.0625};
        static const double v[16] = {-.0625,.0625,-.0625,.0625, .25,.25,.75,.75,
                                     1.0625,.9375,1.0625,.9375, .25,.25,.75,.75};
        double values[16], total = 0;
        sample_points(view, H, u, v, 16, values);
        int good = 0;
        for (int k = 0; k < 16; k += 4) {
            double contrast = (values[k] - values[k + 1]) + (values[k + 2] - values[k + 3]);
            good += contrast >= min_contrast * .25;
            total += contrast;
        }
        return good >= 3 && (!strict || total >= (shadow ? 6.0 : 4.8) * min_contrast);
    }
    int good_sides = 0;
    double all_sides = 0;
    double half_cell = 0.5 / cells;
    for (int side = 0; side < 4; side++) {
        double contrast_sum = 0;
        for (int j = 0; j < 2; j++) {
            double along = 0.25 + 0.5 * j;
            double u = side == 1 ? 1.0 : side == 3 ? 0.0 : along;
            double v = side == 0 ? 0.0 : side == 2 ? 1.0 : along;
            double du = side == 1 ? half_cell : side == 3 ? -half_cell : 0;
            double dv = side == 2 ? half_cell : side == 0 ? -half_cell : 0;
            vec2 white = project(H, u + du, v + dv), black = project(H, u - du, v - dv);
            const double x[2] = {white.x, black.x}, y[2] = {white.y, black.y};
            double value[2];
            sample_at(view, x, y, 2, value);
            contrast_sum += value[0] - value[1];
        }
        good_sides += contrast_sum >= min_contrast * 0.25;
        all_sides += contrast_sum;
        if (good_sides < side) return 0; /* at most 3 - side more sides */
        if (!strict && good_sides == 3) return 1;
    }
    return !(good_sides < 3 || (strict && all_sides < (shadow ? 6.0 : 4.8) * min_contrast));
}

/* These decisions are shared by serial candidates and the parallel pre-pass. */
static double rough_perimeter(int pick[4][2]) {
    double perimeter = 0;
    for (int k = 0; k < 4; k++) {
        int ex = pick[(k + 1) & 3][0] - pick[k][0], ey = pick[(k + 1) & 3][1] - pick[k][1];
        perimeter += sqrt((double)(ex * ex + ey * ey));
    }
    return perimeter;
}

static int rough_quad_too_full(const family_layout *family, const component *comp, int pick[4][2],
                               double *area, double *perimeter) {
    *area = quad_area_pts(pick);
    /* The half-sample rim only increases the available area. A sparse
     * outline clears the fill test before any of its four square roots. */
    *perimeter = -1;
    if (comp->count <= family->fill_limit * (*area + 1.0)) return 0;
    *perimeter = rough_perimeter(pick);
    if (comp->count <= family->fill_limit * (*area + 0.5 * *perimeter + 1.0)) return 0;
    if (!comp->boxed_outline) return 1;
    /* A sampled noisy corner can put dark pixels outside the four chosen corners.
     * Use the occupied outline's area for fill only; keep the original fit geometry. */
    int64_t twice_area = 0;
    for (int k = 0; k < 16; k++) {
        const uint16_t *p = comp->ext[k], *q = comp->ext[(k + 1) & 15];
        twice_area += (int64_t)p[0] * q[1] - (int64_t)p[1] * q[0];
    }
    return comp->count > family->fill_limit * (0.5 * fabs((double)twice_area) + 0.5 * *perimeter + 1.0);
}

enum { QUIET_ZONE_SKIP, QUIET_ZONE_CHECK, QUIET_ZONE_STRICT };

static int rough_screen_mode(int s, int last, int shadow, int piece, int undersized_whole, int min_border_cells) {
    const int strict = shadow || s <= 2 || (s <= 6 && !undersized_whole);
    if (min_border_cells < 22 || !(shadow || piece || (strict && !last))) return QUIET_ZONE_SKIP;
    return strict ? QUIET_ZONE_STRICT : QUIET_ZONE_CHECK;
}

/* The second difference of three crossings cancels a straight side's offset and slope. */
static int bowed_crossings(const image_view *view, vec2 a, vec2 b, double nx, double ny, double reach, double mid) {
    double offset[3];
    for (int k = 0; k < 3; k++) {
        double t = 0.25 * (k + 1), x = a.x + t * (b.x - a.x), y = a.y + t * (b.y - a.y);
        double lo = -reach, hi = reach;
        if (sample_bilinear(view, x + lo * nx, y + lo * ny) <= mid ||
            sample_bilinear(view, x + hi * nx, y + hi * ny) >= mid) return 0;
        while (hi - lo > 0.25) {
            double pos = 0.5 * (lo + hi);
            if (sample_bilinear(view, x + pos * nx, y + pos * ny) > mid) lo = pos;
            else hi = pos;
        }
        offset[k] = 0.5 * (lo + hi);
    }
    return fabs(offset[1] - 0.5 * (offset[0] + offset[2])) > 1.0;
}

/* The proposal vertices come from dark pixels. On a bowed side their chord
 * can run entirely in the quiet zone before reaching the black border. Widen
 * the first profiles only if all four sides bracket the same two plateaus and
 * at least one crossing lies outside the normal stride-sized search window. */
static NAPA_NOINLINE double rough_border_reach(const image_view *view, const vec2 rough[4], double cells,
                                               int min_contrast, double inner, double outer) {
    double bend = 0, lo_black = 255, hi_black = 0, lo_white = 255, hi_white = 0;
    const double sign = signed_area(rough) < 0 ? -1 : 1;
    for (int k = 0; k < 4; k++) {
        vec2 a = rough[k], b = rough[(k + 1) & 3];
        double dx = b.x - a.x, dy = b.y - a.y;
        if (fmax(fabs(dx), fabs(dy)) < NAPA_FINAL_POINTS) return 0;
        double len = vec_length(dx, dy), reach = len / (2 * cells);
        double x = 0.5 * (a.x + b.x), y = 0.5 * (a.y + b.y), nx = -sign * dy / len, ny = sign * dx / len;
        double light = sample_bilinear(view, x - reach * nx, y - reach * ny);
        double dark = sample_bilinear(view, x + reach * nx, y + reach * ny);
        /* Clipped plateaus cannot distinguish coverage from exposure or blur. */
        if (light >= 250 || dark <= 4 || light - dark < min_contrast) return 0;
        lo_white = fmin(lo_white, light), hi_white = fmax(hi_white, light);
        lo_black = fmin(lo_black, dark), hi_black = fmax(hi_black, dark);
        double mid = (light + dark) * 0.5;
        if (((reach > inner && sample_bilinear(view, x + inner * nx, y + inner * ny) > mid) ||
            (reach > outer && sample_bilinear(view, x - outer * nx, y - outer * ny) < mid)) &&
            bowed_crossings(view, a, b, nx, ny, reach, mid))
            bend = fmax(bend, reach);
    }
    return hi_black - lo_black + hi_white - lo_white <= (lo_white - hi_black) * 0.05 ? bend : 0;
}

/* Test that initial profile windows bracket a dark border along a side. A connected background stroke can pull one extreme well past
 * the printed corner while the other three corners remain well supported. */
static int brackets_rough_side(const image_view *view, vec2 a, vec2 b, double inner, double outer, int contrast, int dense_profiles) {
    double dx = b.x - a.x, dy = b.y - a.y;
    double length = vec_length(dx, dy);
    if (length < (dense_profiles ? 3 * (inner + outer) : NAPA_FINAL_POINTS)) return 0;
    double nx = -dy / length, ny = dx / length;
    const int count = dense_profiles ? INITIAL_SIDE_POINTS : 2;
    const double margin = dense_profiles ? NAPA_SIDE_MARGIN : 0;
    for (int j = 0; j < count; j++) {
        double t = margin + (j + 0.5) * ((1 - 2 * margin) / count);
        double x = a.x + t * dx, y = a.y + t * dy;
        if (sample_bilinear(view, x - outer * nx, y - outer * ny) -
            sample_bilinear(view, x + inner * nx, y + inner * ny) < contrast) return 0;
    }
    return 1;
}

/* A line fit needs three distinct profiles. Check from the visible endpoint
 * towards the proposed crossing, leaving half a profile clear of the corner. */
static int visible_profile_span(const image_view *view, vec2 from, vec2 to, double width) {
    double dx = to.x - from.x, dy = to.y - from.y;
    double length = vec_length(dx, dy);
    double span = 2.5 * width;
    return length >= span && sample_is_observed(view, from.x + span * dx / length, from.y + span * dy / length);
}

static int supported_affine_corner(const image_view *view, const vec2 q[4], double inner, double outer,
                                   int contrast, double cells, int allow_clipped, int slender, vec2 corrected[4]) {
    vec2 residual = {q[0].x + q[2].x - q[1].x - q[3].x, q[0].y + q[2].y - q[1].y - q[3].y};
    /* The initial fitter permits this much corner movement in L1 distance.
     * Keep its original proposal when the predicted corner is within reach. */
    if (fabs(residual.x) + fabs(residual.y) <= 2 * (inner + outer) + 2) return 0;
    if (allow_clipped) {
        int clipped = -1, count = 0;
        for (int k = 0; k < 4; k++) {
            if (q[k].x <= 0 || q[k].x >= view->w - 1 || q[k].y <= 0 || q[k].y >= view->h - 1) {
                clipped = k;
                count++;
            }
        }
        /* The frame gives the normal coordinate only up to truncation. If
         * the tangent estimate also lies outside the fit window, seed the
         * missing corner from its three visible neighbours. */
        if (count == 1) {
            int prev = (clipped + 3) & 3, next = (clipped + 1) & 3, opp = (clipped + 2) & 3;
            vec2 pt = {q[prev].x + q[next].x - q[opp].x, q[prev].y + q[next].y - q[opp].y};
            int vertical = q[clipped].x <= 0 || q[clipped].x >= view->w - 1;
            double tangent = vertical ? fabs(pt.y - q[clipped].y) : fabs(pt.x - q[clipped].x);
            if (tangent > inner && !sample_is_observed(view, pt.x, pt.y) &&
                visible_profile_span(view, q[prev], pt, inner + outer) &&
                visible_profile_span(view, q[next], pt, inner + outer)) {
                memcpy(corrected, q, 4 * sizeof *q);
                corrected[clipped] = pt;
                return 1;
            }
        }
    }
    unsigned supported = 0;
    for (int k = 0; k < 4; k++)
        if (brackets_rough_side(view, q[k], q[(k + 1) & 3], inner, outer, contrast, slender)) supported |= 1u << k;
    if (supported == 15) return 0;
    int found = 0;
    for (int k = 0; k < 4; k++) {
        int prev = (k + 3) & 3, next = (k + 1) & 3, opp = (k + 2) & 3;
        unsigned fixed = (1u << next) | (1u << opp);
        if ((supported & fixed) != fixed) continue;
        vec2 pt = {q[prev].x + q[next].x - q[opp].x, q[prev].y + q[next].y - q[opp].y};
        /* Leave a clipped corner to the existing frame-side fit. */
        if (pt.x < 0 || pt.y < 0 || pt.x > view->w - 1 || pt.y > view->h - 1) continue;
        if (!brackets_rough_side(view, q[prev], pt, inner, outer, contrast, slender) ||
            !brackets_rough_side(view, pt, q[next], inner, outer, contrast, slender)) continue;
        /* A displaced extreme on an isolated border leaves a quiet zone
         * beyond the other three corners. Exclude touching prints: their
         * shared dark corner contacts give ambiguous outline ownership. */
        int quiet = 1;
        vec2 quad[4];
        memcpy(quad, q, sizeof quad);
        quad[k] = pt;
        for (int j = 0; j < 4; j++) {
            if (j == k) continue;
            vec2 c = quad[j], opposite = quad[(j + 2) & 3];
            vec2 inset = {(opposite.x - c.x) / (2 * cells), (opposite.y - c.y) / (2 * cells)};
            if (sample_bilinear(view, c.x - inset.x, c.y - inset.y) -
                sample_bilinear(view, c.x + inset.x, c.y + inset.y) < contrast) quiet = 0;
        }
        if (!quiet) continue;
        if (found) return 0;
        memcpy(corrected, q, 4 * sizeof *q);
        corrected[k] = pt;
        found = 1;
    }
    return found;
}

static int slender_outline(const image_view *view, const vec2 q[4], int *clipped) {
    double left = q[0].x, right = left, top = q[0].y, bottom = top;
    for (int i = 1; i < 4; i++) {
        left = fmin(left, q[i].x); right = fmax(right, q[i].x);
        top = fmin(top, q[i].y); bottom = fmax(bottom, q[i].y);
    }
    *clipped = left <= 0 || top <= 0 || right >= view->w - 1 || bottom >= view->h - 1;
    double width = right - left + 1, height = bottom - top + 1;
    return fmax(width, height) >= NAPA_SLENDER_ASPECT * fmin(width, height);
}

static int fit_initial_from_level(const image_view *view, const vec2 rough[4], vec2 fine[4], int s, double scale,
                                   int min_contrast, double *width, double cells, int *frame_sides, int allow_clipped, int coarse) {
    double inner = 0.5 * s * scale + 1.0, outer = 1.5 * s * scale + 1.0;
    vec2 corrected[4];
    if (!view->lens) {
        const int long_first = fmax(fabs(rough[2].x - rough[0].x), fabs(rough[2].y - rough[0].y)) >= NAPA_FINAL_POINTS;
        const int long_second = fmax(fabs(rough[3].x - rough[1].x), fabs(rough[3].y - rough[1].y)) >= NAPA_FINAL_POINTS;
        int clipped = 0;
        const int slender = (long_first || long_second) && slender_outline(view, rough, &clipped);
        /* A contour can put the longer diagonal in either pair of slots. Test
         * a narrow outline in both orientations, requiring all of its initial
         * profiles to corroborate the proposed corner. */
        if ((long_first || (slender && long_second)) &&
            supported_affine_corner(view, rough, inner, outer, min_contrast, cells, allow_clipped, slender, corrected))
            rough = corrected;
        if (long_first || (allow_clipped && clipped && slender)) {
            double bend = rough_border_reach(view, rough, cells, min_contrast, inner, outer);
            inner = fmax(inner, bend);
            outer = fmax(outer, bend);
        }
    }
    /* Coarse samples can outline a small print even at a larger configured
     * minimum. Use the same weighted profiles when its cells are compact. */
    const double compact_span = NAPA_SMALL_CELL_PX * cells;
    const int compact_coarse = !coarse && s > 1 && !view->lens && cells == 8 &&
        fabs(signed_area(rough)) < compact_span * compact_span;
    return fit_initial_sides(view, rough, fine, outer, inner,
                             min_contrast, width, cells, frame_sides, coarse || compact_coarse, allow_clipped);
}

static uint64_t first_fit_hash(const first_fit_key *k) {
    uint64_t h = (uint64_t)(uint32_t)k->whole[4] << 32 | (uint32_t)k->whole[7];
    for (int i = 0; i < 10; i++) {
        uint64_t bits;
        memcpy(&bits, &k->value[i], sizeof bits);
        h = (h ^ bits) * UINT64_C(0x9e3779b97f4a7c15);
        h ^= h >> 29;
    }
    return h;
}

static int first_fit_same(const first_fit_key *a, const first_fit_key *b) {
    return a->p == b->p && memcmp(a->whole, b->whole, sizeof a->whole) == 0 &&
           memcmp(a->value, b->value, sizeof a->value) == 0;
}

/* The outputs exactly as the fit left them: it writes no output it later reads, and stops early without some. */
static int first_fit_replay(const first_fit_entry *e, vec2 fine[4], double *width, int *frame_sides) {
    for (int k = 0; k < 4; k++)
        if ((e->written >> k) & 1) memcpy(&fine[k], &e->fine[k], sizeof fine[k]);
    if (e->written & 16) memcpy(width, &e->width, sizeof *width);
    *frame_sides |= e->frame_sides;
    return e->fit;
}

/* The next entry for a fit to record into. Past the cap the split pass fits again. */
static size_t first_fit_claim(first_fit_memo *memo) {
    if (memo->pool == NULL) return memo->n++;
#ifdef NAPA_ATOMIC_POOL
    return __atomic_fetch_add(&memo->n, 1, __ATOMIC_RELAXED);
#else
    napa_mutex_lock(&memo->pool->lock);
    const size_t at = memo->n++;
    napa_mutex_unlock(&memo->pool->lock);
    return at;
#endif
}

/* Index the ordinary pass's fits for the split pass (serially, between the passes). Returns 0 to replay none. */
static int first_fit_index(first_fit_memo *memo) {
    if (memo->n > FIRST_FIT_MEMO_CAP) memo->n = FIRST_FIT_MEMO_CAP;
    if (memo->n == 0) return 0;
    size_t need = 64;
    while (need < 2 * memo->n) need *= 2;
    if (need > memo->slot_capacity) {
        uint32_t *slots = (uint32_t *)realloc(memo->slots, need * sizeof *slots);
        if (slots == NULL) return 0;
        memo->slots = slots, memo->slot_capacity = need;
    }
    memset(memo->slots, 0, need * sizeof *memo->slots);
    memo->slot_mask = need - 1;
    for (size_t i = 0; i < memo->n; i++) {
        size_t at = first_fit_hash(&memo->entries[i].key) & memo->slot_mask;
        while (memo->slots[at]) at = (at + 1) & memo->slot_mask;
        memo->slots[at] = (uint32_t)(i + 1);
    }
    return 1;
}

/* fit_initial_from_level, recorded by the ordinary pass and replayed by the split pass (first_fit_memo). Outputs the
 * fit leaves untouched are recognised by a quiet NaN payload that arithmetic on finite inputs never produces. */
static int fit_initial_memo(first_fit_memo *memo, const image_view *view, const vec2 rough[4], vec2 fine[4], int s,
                            double scale, int min_contrast, double *width, double cells, int *frame_sides,
                            int allow_clipped, int coarse) {
    if (memo == NULL || view->p != memo->frame || view->lens != NULL)
        return fit_initial_from_level(view, rough, fine, s, scale, min_contrast, width, cells, frame_sides,
                                      allow_clipped, coarse);
    first_fit_entry spare;
    first_fit_entry *e = &spare;
    if (memo->mode == FIRST_FIT_RECORD) {
        const size_t at = first_fit_claim(memo);
        if (at < FIRST_FIT_MEMO_CAP) e = &memo->entries[at];
    }
    e->key.p = view->p;
    e->key.whole[0] = view->w, e->key.whole[1] = view->h, e->key.whole[2] = view->stride, e->key.whole[3] = view->invert;
    e->key.whole[4] = s, e->key.whole[5] = min_contrast, e->key.whole[6] = allow_clipped, e->key.whole[7] = coarse;
    e->key.value[0] = scale, e->key.value[1] = cells;
    for (int k = 0; k < 4; k++) e->key.value[2 + 2 * k] = rough[k].x, e->key.value[3 + 2 * k] = rough[k].y;
    if (memo->mode == FIRST_FIT_REPLAY) {
        for (size_t at = first_fit_hash(&e->key) & memo->slot_mask; memo->slots[at]; at = (at + 1) & memo->slot_mask) {
            const first_fit_entry *r = &memo->entries[memo->slots[at] - 1];
            if (first_fit_same(&r->key, &e->key)) return first_fit_replay(r, fine, width, frame_sides);
        }
        return fit_initial_from_level(view, rough, fine, s, scale, min_contrast, width, cells, frame_sides,
                                      allow_clipped, coarse);
    }
    const uint64_t unset = UINT64_C(0x7ff8a5c0de5eed11);
    for (int k = 0; k < 4; k++) memcpy(&e->fine[k].x, &unset, sizeof unset), memcpy(&e->fine[k].y, &unset, sizeof unset);
    memcpy(&e->width, &unset, sizeof unset);
    e->frame_sides = 0;
    e->fit = fit_initial_from_level(view, rough, e->fine, s, scale, min_contrast, &e->width, cells, &e->frame_sides,
                                    allow_clipped, coarse);
    e->written = memcmp(&e->width, &unset, sizeof unset) ? 16 : 0;
    for (int k = 0; k < 4; k++)
        e->written |= (memcmp(&e->fine[k].x, &unset, sizeof unset) || memcmp(&e->fine[k].y, &unset, sizeof unset)) << k;
    return first_fit_replay(e, fine, width, frame_sides);
}

/* Sample across each side from the centre of the ink rim to the centre of
 * the quiet zone. The least-supported side limits the entire contour. */
static double contour_rim_support(const image_view *im, const double H[9], int min_contrast) {
    double weakest = 8 * 255;
    for (int side = 0; side < 4; side++) {
        double u[16], v[16], samples[16];
        double edge = side & 1 ? 1 : 0;
        double offset = (side & 1 ? 0.5 : -0.5) / 8;
        for (int i = 0; i < 16; i++) {
            double along = ((i / 2) + 0.5) / 8;
            double across = edge + (i & 1 ? -offset : offset);
            u[i] = side < 2 ? along : across;
            v[i] = side < 2 ? across : along;
        }
        sample_points(im, H, u, v, 16, samples);
        double support = 0;
        for (int i = 0; i < 16; i += 2) support += samples[i] - samples[i + 1];
        weakest = fmin(weakest, support);
    }
    return weakest >= 8 * min_contrast ? weakest : 0;
}

static double contour_score(const image_view *im, int picks[4][2], int min_contrast) {
    int clipped = 0;
    vec2 rough[4], fine[4];
    double width;
    rough_corners(picks, 2, 1, 1, 0, 0, rough);
    if (!fit_initial_from_level(im, rough, fine, 2, 1, min_contrast, &width, 8, &clipped, 0, 0) || clipped)
        return 0;
    double H[9];
    square_to_quad(rough, H);
    double original = contour_rim_support(im, H, min_contrast);
    square_to_quad(fine, H);
    return original + contour_rim_support(im, H, min_contrast);
}

/* Sixteen samples share four tile thresholds. Compare a whole row of a small
 * growth window once and remove each connected run from its remaining bits. */
static uint64_t contour_dark_row(const uint8_t *row, const uint8_t *tiles, int samples) {
    uint64_t bits = 0;
    for (int x = 0; x < samples; x += 16) {
        unsigned mask;
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD) && defined(__AARCH64EL__)
        static const uint8_t repeat[16] = {0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3};
        static const uint8_t weights[16] = {1,2,4,8,16,32,64,128,1,2,4,8,16,32,64,128};
        uint32_t t;
        memcpy(&t, tiles + x / 4, sizeof t);
        uint8x16_t th = vqtbl1q_u8(vreinterpretq_u8_u32(vdupq_n_u32(t)), vld1q_u8(repeat));
        uint8x16_t dark = vandq_u8(vcltq_u8(vld1q_u8(row + x), th), vld1q_u8(weights));
        uint8x8_t pairs = vpadd_u8(vget_low_u8(dark), vget_high_u8(dark));
        pairs = vpadd_u8(pairs, pairs);
        mask = vget_lane_u16(vreinterpret_u16_u8(vpadd_u8(pairs, pairs)), 0);
#elif defined(NAPA_SSE2)
        uint32_t thresholds;
        memcpy(&thresholds, tiles + x / 4, 4);
        if (!thresholds) continue;
        __m128i t = _mm_cvtsi32_si128((int)thresholds);
        t = _mm_unpacklo_epi8(t, t);
        t = _mm_unpacklo_epi8(t, t);
        __m128i pixels = _mm_loadu_si128((const __m128i *)(row + x));
        mask = (uint16_t)~_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_max_epu8(pixels, t), pixels));
#else
        mask = 0;
        for (int i = 0; i < 16; i++) mask |= (unsigned)(row[x + i] < tiles[(x + i) / 4]) << i;
#endif
        bits |= (uint64_t)mask << x;
    }
    return bits;
}

/* A candidate job keeps this level's samples and thresholds while the next
 * level is sampled in a separate buffer. All fields are read-only. */
typedef struct {
    const uint8_t *level, *contour_tiles;
    const uint64_t *level_bits;
    const napa_run *runs;
    const family_layout *family;
    int contour_width, contour_bit_stride;
} contour_level;

static contour_level contour_level_for(const napa_detector *det) {
    return (contour_level){det->level, det->contour_tiles, det->level_bits, det->runs, &det->fam,
                           det->contour_width, det->contour_bit_stride};
}

/* Local expansion is measured against the original four-sample tile threshold.
 * Only a changed sample touching the component can change its contour. Reject
 * identical neighbourhoods in two-by-two blocks, the size of a cap tile. */
static int contour_may_change(const contour_level *det, const component *c, int lw) {
    const int tw = det->contour_width;
    if (det->contour_bit_stride) {
        /* Paired labelling already saved the capped classification. Compare
         * the identical two-by-two neighbourhood against its wide threshold.
         * A zero-threshold row contributes no wide bits, even when the
         * labeler skipped it for lack of contrast. */
        const int x0 = (c->minx - 1) & ~1, end = ((c->maxx + 1) & ~1) + 2;
        const int begin = x0 & ~3;
        const int last = ((c->maxy + 1) & ~1) + 1;
        for (int y = (c->miny - 1) & ~1; y <= last; y++) {
            const uint8_t *wide = det->contour_tiles + (size_t)(y / 4) * tw;
            const uint8_t *row = det->level + (size_t)y * lw;
            const uint64_t *bits = det->level_bits + (size_t)y * det->contour_bit_stride;
            int x = begin;
            for (; x < end && x + 16 <= lw; x += 16) {
                uint64_t ink = contour_dark_row(row + x, wide + x / 4, 16);
                if (!ink) continue;
#ifdef NAPA_SSE2
                uint32_t cap32;
                memcpy(&cap32, (const uint8_t *)bits + (x >> 3), sizeof cap32);
                uint64_t capped = cap32 >> (x & 7);
#else
                uint64_t capped = bits[x / 64] >> (x & 63);
                if ((x & 63) > 48) capped |= bits[x / 64 + 1] << (64 - (x & 63));
#endif
                uint64_t mask = UINT64_C(0xffff);
                if (x < x0) mask <<= x0 - x;
                if (end - x < 16) mask &= (UINT64_C(1) << (end - x)) - 1;
                if (ink & ~capped & mask) return 1;
            }
            for (; x < end; x++)
                if (x >= x0 && row[x] < wide[x / 4] && !((bits[x / 64] >> (x & 63)) & 1)) return 1;
        }
        return 0;
    }
    const uint8_t *caps = (const uint8_t *)det->level_bits;
    const int hx0 = (c->minx - 1) / 2, hx1 = (c->maxx + 1) / 2;
    for (int hy = (c->miny - 1) / 2; hy <= (c->maxy + 1) / 2; hy++) {
        const uint8_t *wide = det->contour_tiles + (size_t)(hy / 2) * tw;
        const uint8_t *cap = caps + (size_t)hy * (lw / 2 + 67);
        const uint8_t *row = det->level + (size_t)(2 * hy) * lw;
        int hx = hx0;
#if defined(__aarch64__) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD) && defined(__AARCH64EL__)
        /* Eight caps cover sixteen samples on each of two rows. Load from an
         * even half-tile boundary so each tile threshold is duplicated twice. */
        for (int j = hx0 & ~1; j + 8 <= (lw / 2); j += 8) {
            uint32_t tiles;
            memcpy(&tiles, wide + j / 2, sizeof tiles);
            uint8x8_t t = vreinterpret_u8_u32(vdup_n_u32(tiles));
            uint8x8_t upper = vzip1_u8(t, t), lower = vld1_u8(cap + j);
            if (vmaxv_u8(vclt_u8(lower, upper))) {
                uint8x16_t lo = vcombine_u8(vzip1_u8(lower, lower), vzip2_u8(lower, lower));
                uint8x16_t hi = vcombine_u8(vzip1_u8(upper, upper), vzip2_u8(upper, upper));
                uint8x16_t top = vld1q_u8(row + 2 * j), bot = vld1q_u8(row + lw + 2 * j);
                uint8x16_t changed = vorrq_u8(vandq_u8(vcgeq_u8(top, lo), vcltq_u8(top, hi)),
                                              vandq_u8(vcgeq_u8(bot, lo), vcltq_u8(bot, hi)));
                if (vmaxvq_u8(changed)) break; /* scalar check excludes lanes outside the box */
            }
            hx = j + 8;
            if (hx > hx1) break;
        }
#endif
        for (; hx <= hx1; hx++) {
            const int upper = wide[hx / 2];
            if (!upper) continue;
            const int lower = cap[hx];
            if (lower >= upper) continue;
            const int x = 2 * hx;
            if ((unsigned)(row[x] - lower) < (unsigned)(upper - lower) ||
                (unsigned)(row[x + 1] - lower) < (unsigned)(upper - lower) ||
                (unsigned)(row[lw + x] - lower) < (unsigned)(upper - lower) ||
                (unsigned)(row[lw + x + 1] - lower) < (unsigned)(upper - lower)) return 1;
        }
    }
    return 0;
}

typedef struct { uint8_t y, left, right; } contour_span;

/* The carry from a seed in an ink run propagates through the rest of that
 * run. Reverse the bits for the same propagation toward its left endpoint. */
static inline uint64_t reverse_contour_bits(uint64_t x) {
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
    uint64_t reversed;
    __asm__("rbit %0, %1" : "=r"(reversed) : "r"(x));
    return reversed;
#elif (defined(NAPA_SSE2) || (defined(NAPA_NO_SIMD) && (defined(__x86_64__) || defined(_M_X64)))) && (defined(__GNUC__) || defined(__clang__))
    x = __builtin_bswap64(x);
    x = ((x >> 1) & UINT64_C(0x5555555555555555)) | ((x & UINT64_C(0x5555555555555555)) << 1);
    x = ((x >> 2) & UINT64_C(0x3333333333333333)) | ((x & UINT64_C(0x3333333333333333)) << 2);
    return ((x >> 4) & UINT64_C(0x0f0f0f0f0f0f0f0f)) | ((x & UINT64_C(0x0f0f0f0f0f0f0f0f)) << 4);
#else
    x = ((x >> 1) & UINT64_C(0x5555555555555555)) | ((x & UINT64_C(0x5555555555555555)) << 1);
    x = ((x >> 2) & UINT64_C(0x3333333333333333)) | ((x & UINT64_C(0x3333333333333333)) << 2);
    x = ((x >> 4) & UINT64_C(0x0f0f0f0f0f0f0f0f)) | ((x & UINT64_C(0x0f0f0f0f0f0f0f0f)) << 4);
    x = ((x >> 8) & UINT64_C(0x00ff00ff00ff00ff)) | ((x & UINT64_C(0x00ff00ff00ff00ff)) << 8);
    x = ((x >> 16) & UINT64_C(0x0000ffff0000ffff)) | ((x & UINT64_C(0x0000ffff0000ffff)) << 16);
    return (x >> 32) | (x << 32);
#endif
}

static int grow_contour_rows(const contour_level *det, const component *c, int ox, int oy, int w, int h, int lw,
                             uint8_t *left, uint8_t *right, int samples) {
    uint64_t dark[136], pending[136] = {0};
    uint8_t loaded[136] = {0}, stack[136];
    const int x0 = ox & ~3, offset = ox - x0, seedx = c->ext[0][0] - x0, seedy = c->ext[0][1] - oy;
    const uint64_t window = (UINT64_MAX >> (64 - w)) << offset;
    const uint64_t ends = (UINT64_C(1) << offset) | (UINT64_C(1) << (offset + w - 1));
    int top = 1, count = 0;
    stack[0] = (uint8_t)seedy;
    pending[seedy] = UINT64_C(1) << seedx;
    while (top) {
        int y = stack[--top];
        uint64_t seeds = pending[y];
        pending[y] = 0;
        if (!loaded[y]) {
            const uint8_t *row = det->level + (size_t)(oy + y) * lw + x0;
            const uint8_t *tiles = det->contour_tiles + (size_t)((oy + y) / 4) * det->contour_width + x0 / 4;
            dark[y] = contour_dark_row(row, tiles, samples) & window;
            loaded[y] = 1;
        }
        seeds &= dark[y];
        if (!seeds) continue;
        if (!y || y == h - 1) return 0;
        uint64_t ink = dark[y], reversed = reverse_contour_bits(ink), back_seeds = reverse_contour_bits(seeds);
        uint64_t run = seeds | (ink & ~(ink + seeds)) | reverse_contour_bits(reversed & ~(reversed + back_seeds));
        if (run & ends) return 0;
        dark[y] &= ~run;
        count += napa_popcount64(run);
        if (count > 2 * c->count) return 0;
        int a = napa_ctz64(run) - offset, b = 63 - napa_clz64(run) - offset;
        if (a < left[y]) left[y] = (uint8_t)a;
        if (b > right[y]) right[y] = (uint8_t)b;
        uint64_t reach = run | (run << 1) | (run >> 1);
        for (int n = y - 1; n <= y + 1; n += 2) {
            uint64_t fresh = loaded[n] ? reach & dark[n] : reach;
            if (!fresh) continue;
            if (!pending[n]) stack[top++] = (uint8_t)n;
            pending[n] |= fresh;
        }
    }
    return count;
}

/* Grow complete runs. Marking a run as soon as it is queued bounds both the
 * stack and the total work by the accepted area. Keep its horizontal extrema
 * for the ordinary component geometry, in the original raster tie order. */
static int grow_contour(const contour_level *det, const component *c, component *grown,
                        int ox, int oy, int w, int h, int lw) {
    uint8_t seen[4096], left[136], right[136] = {0};
    contour_span stack[1024];
    memset(left, w, (size_t)h);
    const int seedx = c->ext[0][0] - ox, seedy = c->ext[0][1] - oy;
    int count;
    int samples = (w + (ox & 3) + 15) & ~15;
    if (samples <= 64 && (ox & ~3) + samples <= lw) {
        count = grow_contour_rows(det, c, ox, oy, w, h, lw, left, right, samples);
    } else {
        int top = 1;
        count = 0;
        memset(seen, 0, (size_t)w * h);
        stack[0] = (contour_span){(uint8_t)(seedy - 1), (uint8_t)seedx, (uint8_t)seedx};
        int seed = 1;
        while (top) {
            const contour_span span = stack[--top];
            for (int dy = seed ? 1 : -1; dy <= 1; dy += 2) {
                const int y = span.y + dy;
                const uint8_t *row = det->level + (size_t)(oy + y) * lw + ox;
                const uint8_t *th = det->contour_tiles + (size_t)((oy + y) / 4) * det->contour_width;
                uint8_t *mark = seen + y * w;
                int lo = span.left - !seed, hi = span.right + !seed;
                for (int x = lo; x <= hi; x++) {
                    if (mark[x] || row[x] >= th[(ox + x) / 4]) continue;
                    if (y == 0 || y == h - 1) return 0;
                    int a = x, b = x;
                    while (a > 0 && row[a - 1] < th[(ox + a - 1) / 4]) a--;
                    while (b + 1 < w && row[b + 1] < th[(ox + b + 1) / 4]) b++;
                    if (!a || b == w - 1) return 0;
                    count += b - a + 1;
                    if (count > 2 * c->count) return 0;
                    memset(mark + a, 1, (size_t)(b - a + 1));
                    if (a < left[y]) left[y] = (uint8_t)a;
                    if (b > right[y]) right[y] = (uint8_t)b;
                    stack[top++] = (contour_span){(uint8_t)y, (uint8_t)a, (uint8_t)b};
                    x = b;
                }
            }
            seed = 0;
        }
    }
    if (count <= c->count) return 0;
    *grown = *c;
    grown->count = count;
    grown->work.rows.aspect = 0;
    grown->has_extrema = 0;
    for (int y = 0; y < h; y++) {
        if (left[y] == w) continue;
        int a = ox + left[y], b = ox + right[y];
        grown->work.rows.x0 = a, grown->work.rows.x1 = b, grown->work.rows.y = oy + y;
        comp_flush_row(grown);
        if (a < grown->minx) grown->minx = a;
        if (b > grown->maxx) grown->maxx = b;
        if (oy + y < grown->miny) grown->miny = oy + y;
        if (oy + y > grown->maxy) grown->maxy = oy + y;
    }
    return 1;
}
static void finish_candidate_extrema(component *, const napa_run *, const int32_t *, int, const uint64_t *, int);
static void choose_contour(const contour_level *det, const image_view *view, component *c, int contrast,
                           const int32_t *next_run, int head, int stride) {
    const int bw = c->maxx - c->minx + 1, bh = c->maxy - c->miny + 1;
    /* At more than two samples per cell in both axes the capped outline
     * already resolves the single-cell rim at this level. */
    if ((!next_run && !c->count) || c->count > 512 || bw > 64 || bh > 64 || (bw > 16 && bh > 16)) return;
    const int lw = (view->w + 1) / 2, lh = (view->h + 1) / 2;
    const int padx = bw / 2 + 3, pady = bh / 2 + 3;
    if ((bw + 2 * padx) * (bh + 2 * pady) > 4096) return;
    /* Keep the full two-by-two cap neighbourhood. The growth window may
     * stop at the frame edge: a contour reaching that boundary is rejected. */
    if (c->minx < 1 || c->miny < 1 || ((c->maxx + 1) | 1) >= lw || ((c->maxy + 1) | 1) >= lh) return;
    const int ox = c->minx > padx ? c->minx - padx : 0, oy = c->miny > pady ? c->miny - pady : 0;
    const int endx = c->maxx + 1 + padx, endy = c->maxy + 1 + pady;
    const int w = (endx < lw ? endx : lw) - ox, h = (endy < lh ? endy : lh) - oy;
    if (!contour_may_change(det, c, lw)) return;
    if (next_run) {
        finish_candidate_extrema(c, det->runs, next_run, head, det->level_bits, stride);
        if (c->count > 512) return;
    }
    component grown;
    if (!grow_contour(det, c, &grown, ox, oy, w, h, lw)) return;
    int a[4][2], b[4][2];
    if (memcmp(c->ext, grown.ext, sizeof grown.ext) == 0) return;
    rough_pick(c, 0, a);
    rough_pick(&grown, 0, b);
    if (memcmp(a, b, sizeof a) == 0) return;
    double area, perimeter;
    if (rough_quad_too_full(det->family, &grown, b, &area, &perimeter)) return;
    vec2 rough[4];
    rough_corners(b, 2, 1, 1, 0, 0, rough);
    if (!quiet_zone_passes(view, rough, 1, 8, contrast, 0, 0)) return;
    double wide = contour_score(view, b, contrast);
    if (wide <= 0) return;
    double narrow = contour_score(view, a, contrast);
    if (wide > narrow) *c = grown;
}

typedef struct {
    napa_detector *det;
    const image_view *view;
    int count, contrast, stride, deferred;
    contour_level level;
} contour_job;

static void choose_contours(void *arg, int block, int worker) {
    (void)worker;
    contour_job *job = arg;
    napa_detector *det = job->det;
    int end = (block + 1) * 8;
    if (end > job->count) end = job->count;
    for (int i = block * 8; i < end; i++) {
        component *c = &det->cands[i];
        choose_contour(&job->level, job->view, c, job->contrast, job->deferred ? det->cand_runs : NULL,
                       job->deferred ? c->work.rows.x0 : 0, job->stride);
        if (!job->deferred || c->count) {
            c->work.candidate.fate = CANDIDATE_UNTRIED;
            c->work.candidate.piece_count = 0;
        }
    }
}

/* Geometry passed from the early decode into final fitting. It owns no component or queue pointers. */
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
        if (cap < det->recovery_capacity || cap > SIZE_MAX / sizeof(recovery_fit)) {
            det->recovery_failed = 1;
            return;
        }
        recovery_fit *next = (recovery_fit *)realloc(det->recovery_fits, cap * sizeof *next);
        if (!next) {
            det->recovery_failed = 1;
            return;
        }
        det->recovery_fits = next, det->recovery_capacity = cap;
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
 * policy p, the caller's and the family's limits, none in shadow recovery, and the piece limit for a piece. */
static int redecode_within_limits(const napa_detector *det, const decode_policy *p, int hamming) {
    return within_bit_limit(p, hamming) && hamming <= p->params->max_hamming && hamming <= det->fam.max_hamming &&
        (!p->shadow || hamming == 0) && (!p->piece || hamming <= det->fam.piece_hamming);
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
                             const vec2 rough[4], double regrow_extent, candidate_outcome *out, pass_timer *timer);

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
    if (!extended_shape || !((det->fam.piece_hamming < 0 && params->min_border_cells < 28) ||
                             (undersized_whole && params->max_hamming != 0))) return params;
    *strict = *params;
    if (det->fam.piece_hamming < 0) strict->min_border_cells = 28;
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
    int ordinary_jobs; /* the indices after these (and after next) each take a deferred fine whole (decode_whole_ahead) */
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
static void decode_whole_ahead(const memo_job *j, napa_detector *wd, int index);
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
        if (n > UINT32_MAX / NAPA_MAX_THREADS || n > SIZE_MAX / sizeof *arena->entries) return 0;
        lens_replay *p = (lens_replay *)realloc(arena->entries, n * sizeof *p);
        if (p == NULL) return 0;
        arena->entries = p, arena->capacity = n;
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
                             double regrow_extent, candidate_outcome *out, pass_timer *timing,
                             replay_arena *arena, uint32_t *handle) {
    if (view->lens == NULL)
        return decode_and_refine(wd, view, policy, fit, rough, regrow_extent, out, timing);
    lens_memo memo = {0};
    lens_query query;
    query.queried = 0;
    napa_lens lens = *view->lens;
    lens.memo = &memo, lens.replay = &query;
    image_view local = *view;
    local.lens = &lens;
    const int result = decode_and_refine(wd, &local, policy, fit, rough, regrow_extent, out, timing);
    out->view.lens = view->lens;
    *handle = 0;
    if (result == 0 && query.queried) {
        memo.f.L = view->lens;
        if (!push_lens_replay(arena, &query, &memo)) return -2; /* let the serial consumer retry */
        const size_t worker = wd == det ? 0 : (size_t)(wd - det->workers) + 1;
        *handle = (uint32_t)(arena->count * NAPA_MAX_THREADS + worker);
    }
    return result;
}

#ifdef NAPA_LENS_REPLAY_DIAGNOSTICS
NAPA_API void napa_lens_replay_counts(const napa_detector *det, uint64_t counts[8]) {
    memcpy(counts, det->lens_replay_counts, sizeof det->lens_replay_counts);
}
#define LENS_REPLAY_COUNT(det, k) ((void)++(det)->lens_replay_counts[k])
#else
#define LENS_REPLAY_COUNT(det, k) ((void)(det))
#endif

/* Called only at the serial decode boundary, after coverage and failed-quad checks. Even a
 * failed decode has changed the memo. A skipped candidate must leave it alone. */
static int take_lens_replay(napa_detector *det, uint32_t handle, int whole) {
    if (!handle) {
        LENS_REPLAY_COUNT(det, 0);
        return 1;
    }
    const napa_detector *wd = thread_detector(det, handle % NAPA_MAX_THREADS);
    const replay_arena *arena = whole ? &wd->lens_wholes : &wd->lens_candidates;
    const lens_replay *result = &arena->entries[handle / NAPA_MAX_THREADS - 1];
    lens_memo *m = &det->lens_cache;
    if (m->valid) {
        if (same_corners(result->query.first, m->key)) {
            LENS_REPLAY_COUNT(det, 1);
            return 0;
        }
        if (m->chained && same_corners(result->query.first, m->next)) {
            LENS_REPLAY_COUNT(det, 2);
            return 0;
        }
        if (lens_memo_near(m, result->query.first, result->query.straight)) {
            LENS_REPLAY_COUNT(det, 3);
            return 0;
        }
    }
    *m = result->after;
    LENS_REPLAY_COUNT(det, 4);
    return 1;
}

/* The loop's decode_and_refine for a candidate whose first fit the pre-pass made, worked out ahead on this thread's
 * detector wd, with the same rough quad, fit, thresholds and regrowth extent the loop would use. Whether the loop
 * gets that far (coverage, failed quads, duplicates) is still decided there, in candidate order. */
static void decode_ahead(const memo_job *j, napa_detector *wd, cand_memo *m, const component *comp, int bw, int bh,
                         double best_area, double perim_q, const vec2 rough[4]) {
    const int s = j->s;
    const int extended_shape = whole_is_extended(j->base, s, j->last, 0, comp, bw, bh, best_area);
    if (extended_shape && extended_shape_rejected(comp, m->pick, best_area, perim_q, j->params->min_tag_px < 16 && j->det->fam.width == 8)) return; /* the loop stops before decoding */
    napa_params strict_border;
    const napa_params *decode_params = candidate_decode_params(wd, j->params, extended_shape, 0, &strict_border);
    candidate_fit fit;
    fit.reach = 0.5 * ((1.5 * s * j->smax + 1.0) + (0.5 * s * j->smax + 1.0));
    fit.edge_w = m->edge_w, fit.frame_sides = m->frame_sides;
    memcpy(fit.fine, m->fine, sizeof fit.fine);
    const double big_px = s * (bw * j->sx > bh * j->sy ? bw * j->sx : bh * j->sy);
    const decode_policy policy = {j->params, decode_params, j->shadow, 0, -1};
    pass_timer timing = {0};
    const double regrow_extent = regrow_extent_for(0, j->shadow, 0, j->base, j->shaped, s, big_px);
    m->ahead = decode_lens_ahead(j->det, wd, j->view, &policy, &fit, rough, regrow_extent,
                                 &m->outcome, &timing, &wd->lens_candidates, &m->replay) == 0;
}

/* The pixel-space fit has no lens memo or parent-fate side effects. */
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
                                           j->params->min_tag_px < 16 && j->cells == 8,
                                           j->base >= 3 && j->cells == 8 && !piece && !j->shadow);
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
        decode_whole_ahead(j, thread_detector(det, worker), j->whole_base + index - j->ordinary_jobs);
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
            extended_shape_rejected(comp, m->pick, best_area, perim_q, j->params->min_tag_px < 16 && j->det->fam.width == 8)) continue;
        vec2 rough[4];
        rough_corners(m->pick, j->s, j->sx, j->sy, j->offx, j->offy, rough);
        memo_first_fit(j, m, rough, 0, undersized_whole);
        if (j->ahead && m->fit > 0) /* decoding ahead implies one detector per pool thread */
            decode_ahead(j, thread_detector(det, worker), m, comp, bw, bh, best_area, perim_q, rough);
    }
}

/* Decoding ahead on the pool's threads needs every path decoding and refining can take to leave the detector alone:
 * no camera gamma (its linear frame), small-tag regrowth budget, soft capture or grid probe, and the tone tables built
 * first. Those paths, and the code stamps, are all the shared state that decoding and refining write. */
static int can_decode_ahead(napa_detector *det) {
#ifdef NAPA_PROFILE
    (void)det;
    return 0; /* the stage timers are one set for the process */
#else
    return det->worker_count == det->threads - 1 && !det->has_camera_gamma && det->regrow_left <= 0 &&
        !det->soft_capturing && det->grid_probe == NULL && tone_prepare(det);
#endif
}

/* Camera gamma disables decode-ahead. The remaining per-frame settings are scalar. */
static void prepare_workers(napa_detector *det) {
    for (int w = 0; w < det->worker_count; w++) {
        napa_detector *wd = &det->workers[w];
        wd->align_corners = det->align_corners, wd->tone_blur = det->tone_blur;
    }
}

/* Room for the pre-pass's results for ncand candidates. */
static int memo_reserve(napa_detector *det, int ncand) {
#if SIZE_MAX <= UINT32_MAX
    if ((size_t)ncand > SIZE_MAX / sizeof(cand_memo)) return 0;
#endif
    if ((size_t)ncand > det->memo_capacity) {
        cand_memo *m = (cand_memo *)realloc(det->memo, (size_t)ncand * sizeof(cand_memo));
        if (m != NULL) det->memo = m;
        int32_t *o = m != NULL ? (int32_t *)realloc(det->memo_order, (size_t)ncand * sizeof(int32_t)) : NULL;
        if (o != NULL) det->memo_order = o, det->memo_capacity = (size_t)ncand;
    }
    return (size_t)ncand <= det->memo_capacity;
}

/* log2 of a candidate's box area, largest first. */
static int area_rank(const component *c) {
    unsigned a = (unsigned)(c->maxx - c->minx + 1) * (unsigned)(c->maxy - c->miny + 1);
#if defined(__GNUC__) || defined(__clang__)
    return napa_clz64((uint64_t)a | 1) - 32;
#else
    int log = 0;
    while (a > 1) a >>= 1, log++;
    return 31 - log;
#endif
}

static int params_valid(const napa_params *params) {
    return params != NULL && params->min_tag_px >= 8 && params->min_tag_px <= 30000 &&
        params->max_hamming >= 0 && params->max_hamming <= 3 &&
        params->min_contrast >= 1 && params->min_contrast <= 255 &&
        params->min_border_cells >= 0 && params->min_border_cells <= 28 &&
        params->sharpening_x100 >= 0 && params->sharpening_x100 <= 100 &&
        params->split_touching >= 0 && params->split_touching <= 2;
}

/* The converged profile and its alternate geometric hypotheses. */
typedef struct {
    vec2 finer[4], alternative[4], curved[4], lens_quad[4];
    double edge_w, cell, side_widths_seen[2], side_level[4];
    edge_levels lv, final_lv;
    int lens_ok, cut, accepted_blur;
    napa_detection d;
} refined_quad;

typedef struct {
    int corrected_border, accepted_clip, near_frame, corner_out[4];
    double edge_shift, measured_bias, whole_share, bias_estimate, payload_agreement, accepted_border_level, curve_span;
} border_correction;

/* Each side's two border cells at each end (the corner cell and its neighbour along the side) as a fraction of the way
 * from the tag's black to its white: about 0 where the side runs along the border, about 1 where it runs out on the quiet
 * zone. levels[side][end], sides top, right, bottom, left of q's square; end 0 at the side's first corner. 0 if the
 * border can't be read. */
static int side_end_levels_whiter(const family_layout *L, const image_view *im, const vec2 q[4], int min_contrast,
                                  int whiter, double levels[4][2], double outer_level[4]) {
    const int W = L->width, o = L->outer, G = L->grid;
    double H[9], grid[256], border[64], ring[4 * 16 + 4], black, white;
    square_to_quad(q, H);
    if (read_border(L, im, H, min_contrast, grid, border, &black, &white, outer_level != NULL ? ring : NULL) < 0 || white <= black) return 0;
    if (outer_level != NULL) {
        double sum[4] = {0, 0, 0, 0};
        const int side_off = 2 * (W + 2);
        for (int i = 2; i < W; i++) {
            sum[0] += ring[2 * i];
            sum[2] += ring[2 * i + 1];
            sum[3] += ring[side_off + 2 * (i - 1)];
            sum[1] += ring[side_off + 2 * (i - 1) + 1];
        }
        for (int k = 0; k < 4; k++) outer_level[k] = (sum[k] / (W - 2) - black) / (white - black);
    }
    for (int k = 0; k < 4; k++)
        for (int e = 0; e < 2; e++) {
            double cell[3];
            for (int j = 0; j <= 2; j++) {
                const int along = e ? W - 1 - j : j;
                cell[j] = grid[((k == 0 ? 0 : k == 2 ? W - 1 : along) + o) * G + (k == 1 ? W - 1 : k == 3 ? 0 : along) + o];
            }
            /* whiter: the corner cell also lies on the other side's border, so when only this side pivots out it
             * stays dark; judge the end by the whiter of its two pairs. The corner repair keeps the plain pair. */
            const double pair = whiter && cell[1] + cell[2] > cell[0] + cell[1] ? cell[1] + cell[2] : cell[0] + cell[1];
            levels[k][e] = (0.5 * pair - black) / (white - black);
        }
    return 1;
}

static int side_end_levels(const family_layout *L, const image_view *im, const vec2 q[4], int min_contrast,
                           double levels[4][2]) {
    return side_end_levels_whiter(L, im, q, min_contrast, 0, levels, NULL);
}

/* The two side ends that meet at each corner, as (side, end) of side_end_levels: corner 0 is side 0's start and side
 * 3's start. */
static const int corner_ends[4][2][2] = {{{0, 0}, {3, 0}}, {{0, 1}, {1, 0}}, {{1, 1}, {2, 1}}, {{2, 0}, {3, 1}}};

/* The whitest of the corner's two side ends that across marks, from side_end_levels (0 when it marks neither). levels
 * is read only, but a const parameter would need a cast at every call in C99. */
static double corner_end_level(double levels[4][2], int corner, const int across[2]) {
    double level = 0;
    for (int j = 0; j < 2; j++) {
        const double v = levels[corner_ends[corner][j][0]][corner_ends[corner][j][1]];
        if (across[j] && v > level) level = v;
    }
    return level;
}

static void correct_border_geometry(napa_detector *det, const image_view *rview, const decode_policy *policy,
                                    refined_quad *q, border_correction *c) {
    const int W = det->fam.width;
    const double cells = det->fam.cells;
    /* A side whose border cells read white was fitted one cell out, on the quiet zone's outer
     * edge (the payload still decodes through error correction). Move it in by a cell, refit,
     * and keep the result if it decodes the same tag with a darker border. */
    int bad = 0;
    c->corrected_border = 0;
    c->accepted_clip = 0;
    c->edge_shift = 0; /* the measured bias moved every side by this, without visible clipping */
    c->measured_bias = 0; c->whole_share = 0; c->payload_agreement = 1;
    double level_before = 0;
    for (int k = 0; k < 4; k++) {
        bad |= (q->side_level[k] > 0.3) << k;
        level_before += q->side_level[k];
    }
    /* A side that pivoted out reads black at the end it pivots on (that end runs along the border) and white at
     * the end that left it: moving the whole side in a cell would pull the anchored end into the tag, so leave
     * such sides to the corner repair below. Conversely, if the quiet-zone strip one cell outside a bad side reads
     * dark, the side was fitted one cell inward onto the payload and must step outward by a cell instead. */
    double end_levels[4][2], outer_levels[4];
    int outward = 0;
    if (bad && side_end_levels_whiter(&det->fam, rview, q->finer, policy->params->min_contrast, 1, end_levels, outer_levels))
        for (int k = 0; k < 4; k++) {
            if (!((bad >> k) & 1)) continue;
            if (outer_levels[k] < 0.3) {
                outward |= 1 << k;
                continue;
            }
            const double lo = end_levels[k][0] < end_levels[k][1] ? end_levels[k][0] : end_levels[k][1];
            const double hi = end_levels[k][0] < end_levels[k][1] ? end_levels[k][1] : end_levels[k][0];
            if (lo < 0.15 && hi > 0.6) bad &= ~(1 << k);
        }
    c->accepted_border_level = level_before;
    if (bad && bad != 15 && !q->cut) {
        double Hs[9], orig_perim = 0, perim = 0;
        for (int k = 0; k < 4; k++) orig_perim += vec_length(q->finer[(k + 1) & 3].x - q->finer[k].x, q->finer[(k + 1) & 3].y - q->finer[k].y);
        square_to_quad(q->finer, Hs);
        double one = 1.0 / W, rest = (W - 1.0) / W;
        double u0 = (bad & 8) ? ((outward & 8) ? -one : one) : 0;
        double v0 = (bad & 1) ? ((outward & 1) ? -one : one) : 0;
        double u1 = (bad & 2) ? ((outward & 2) ? 1.0 + one : rest) : 1;
        double v1 = (bad & 4) ? ((outward & 4) ? 1.0 + one : rest) : 1;
        vec2 moved[4];
        int moved_ok = project_checked(Hs, u0, v0, &moved[0]) && project_checked(Hs, u1, v0, &moved[1]) &&
                       project_checked(Hs, u1, v1, &moved[2]) && project_checked(Hs, u0, v1, &moved[3]);
        for (int k = 0; k < 4 && moved_ok; k++) {
            if (moved[k].x < -(double)rview->w || moved[k].x > 2.0 * rview->w ||
                moved[k].y < -(double)rview->h || moved[k].y > 2.0 * rview->h)
                moved_ok = 0;
        }
        if (moved_ok && signed_area(moved) * signed_area(q->finer) <= 0) moved_ok = 0;
        for (int k = 0; k < 4 && moved_ok; k++) perim += vec_length(moved[(k + 1) & 3].x - moved[k].x, moved[(k + 1) & 3].y - moved[k].y);
        double r = 0.45 * perim / (4.0 * W);
        if (moved_ok && !(perim <= 3.0 * orig_perim && r >= 1.0 && r <= 16384.0)) moved_ok = 0;
        vec2 fixed[4];
        napa_detection d2;
        double side2[4], level_after = 0, edge_w = q->edge_w;
        edge_levels lv = q->lv, final_lv2 = q->final_lv;
        /* The moved side starts tilted (it came from a skewed quad): fit, then refit once re-centred
         * in a window just wide enough for the edge, as the main refinement converges. */
        double r2 = 1.25 * edge_w > 1.5 ? 1.25 * edge_w : 1.5;
        vec2 first[4];
        int refit = moved_ok && fit_sides(rview, moved, first, r, r, policy->params->min_contrast, 0, NAPA_FINAL_POINTS, &edge_w, &lv, cells, NULL);
        if (refit && r2 < r) refit = fit_sides(rview, first, fixed, r2, r2, policy->params->min_contrast, 0, NAPA_FINAL_POINTS, &edge_w, &lv, cells, NULL);
        else if (refit) memcpy(fixed, first, sizeof fixed);
        if (refit && decode_quad(det, rview, fixed, policy->decode_params, 0, &d2, side2, &final_lv2, NULL) &&
            within_bit_limit(policy, d2.hamming) && d2.id == q->d.id) {
            for (int k = 0; k < 4; k++) level_after += side2[k];
            if (level_after < level_before - 0.2) {
                q->d = d2;
                c->corrected_border = 1;
                c->accepted_border_level = level_after;
                q->edge_w = edge_w, q->lv = lv, q->final_lv = final_lv2;
                memcpy(q->finer, fixed, sizeof q->finer);
                memcpy(q->alternative, fixed, sizeof q->alternative);
                memcpy(q->curved, fixed, sizeof q->curved);
                q->lens_ok = 0;
            }
        }
    }
    /* A corner fitted out on the quiet zone (a speck of the margin joined the blob there): one side pivots out at that
     * end, or both sides meeting there do. The sides as a whole needn't read white, but their border cells next to that
     * corner do. Step the corner in a cell at a time, square to each side whose end there reads white, until those
     * cells read dark, refit twice in a narrow window, and keep the result if the same tag decodes with them dark and
     * the border as a whole no lighter. Steps may pass through a decode with more corrected bits; the repair as a
     * whole must not end with more. */
    const refined_quad before_ends = *q;
    const border_correction before_c = *c;
    /* Each pass repairs the whitest corner end; a pass that keeps nothing ends the repair. */
    for (int rep = 0; rep < 3 && !q->cut && bad != 15; rep++) {
        double levels[4][2], end_white = 0.6;
        int corner = -1;
        /* If every decoded border cell was below the midpoint, no pair of end cells can exceed 0.6. */
        if (q->final_lv.all_border_dark) break;
        if (side_end_levels(&det->fam, rview, q->finer, policy->params->min_contrast, levels))
            for (int k = 0; k < 4; k++)
                for (int j = 0; j < 2; j++)
                    if (levels[corner_ends[k][j][0]][corner_ends[k][j][1]] > end_white)
                        end_white = levels[corner_ends[k][j][0]][corner_ends[k][j][1]], corner = k;
        if (corner < 0) break;
        /* Step the corner in square to each side whose end there reads white: one side when only that side pivoted
         * out, both when the corner itself sits out on the margin. */
        int across[2];
        for (int j = 0; j < 2; j++) across[j] = levels[corner_ends[corner][j][0]][corner_ends[corner][j][1]] > 0.6;
        vec2 trial[4];
        memcpy(trial, q->finer, sizeof trial);
        double level = end_white;
        for (int step = 0; step < 3 && level > 0.6; step++) {
            double Hs[9], cu = (corner == 1 || corner == 2) ? 1.0 : 0.0, cv = corner >= 2 ? 1.0 : 0.0;
            for (int j = 0; j < 2; j++) {
                if (!across[j]) continue;
                const int side = corner_ends[corner][j][0];
                if (side == 0) cv += 1.0 / W; else if (side == 2) cv -= 1.0 / W; else if (side == 1) cu -= 1.0 / W; else cu += 1.0 / W;
            }
            square_to_quad(trial, Hs);
            trial[corner] = project(Hs, cu, cv);
            if (!side_end_levels(&det->fam, rview, trial, policy->params->min_contrast, levels)) break;
            level = corner_end_level(levels, corner, across);
        }
        if (level >= end_white - 0.3) break;
        const double reach = 1.25 * q->edge_w > 1.5 ? 1.25 * q->edge_w : 1.5;
        vec2 fixed[4];
        napa_detection d2;
        double side2[4], level_after = 0, edge_w = q->edge_w;
        edge_levels lv = q->lv, final_lv2 = q->final_lv;
        vec2 first[4];
        if (!fit_sides(rview, trial, first, reach, reach, policy->params->min_contrast, 0, NAPA_FINAL_POINTS, &edge_w, &lv, cells, NULL) ||
            !fit_sides(rview, first, fixed, reach, reach, policy->params->min_contrast, 0, NAPA_FINAL_POINTS, &edge_w, &lv, cells, NULL) ||
            signed_area(fixed) * signed_area(q->finer) <= 0 ||
            !decode_quad(det, rview, fixed, policy->decode_params, 0, &d2, side2, &final_lv2, NULL) ||
            d2.id != q->d.id || !redecode_within_limits(det, policy, d2.hamming))
            break;
        for (int k = 0; k < 4; k++) level_after += side2[k];
        if (!side_end_levels(&det->fam, rview, fixed, policy->params->min_contrast, levels)) break;
        const double end_after = corner_end_level(levels, corner, across);
        if (!(end_after < 0.5 && end_after < end_white - 0.3 && level_after <= c->accepted_border_level)) break;
        q->d = d2;
        c->corrected_border = 1;
        c->accepted_border_level = level_after;
        q->edge_w = edge_w, q->lv = lv, q->final_lv = final_lv2;
        memcpy(q->finer, fixed, sizeof q->finer);
        /* The fits' alternatives described the quad before the repair. */
        memcpy(q->alternative, fixed, sizeof q->alternative);
        memcpy(q->curved, fixed, sizeof q->curved);
        q->lens_ok = 0;
    }
    if (q->d.hamming > before_ends.d.hamming) *q = before_ends, *c = before_c;
    /* Clipped levels, and gamma-encoded images under blur, bias every edge the same way: the half-level
     * isn't the true edge. Measure the bias from the border's own width, which is one cell whatever the
     * camera, and undo it. Without visible clipping only a clear narrowing counts: gamma can only narrow a
     * black border, while a border that looks wider than a cell is blur, which needs no correction. */
    c->bias_estimate = 0; /* set even when the sides disagree and the correction is set aside */
    if (!q->cut) {
        double disagreement = 0;
        const int samples = border_bias(&det->fam, rview, q->finer, q->final_lv.black, q->final_lv.white, &c->bias_estimate, &disagreement);
        const double delta = c->bias_estimate;
        const int clipped = q->final_lv.white >= 250 || q->final_lv.black <= 4;
        const double enough_bias = samples >= 4 && fabs(delta) < 1.5
            ? (clipped ? fade(fabs(delta), 0.02 - NAPA_FADE_CLIPPED_BIAS, 0.02 + NAPA_FADE_CLIPPED_BIAS)
                       : fade(delta, 0.1 - NAPA_FADE_BIAS_STEP, 0.1 + NAPA_FADE_BIAS_STEP))
            : 0;
        double share = enough_bias * (1 - fade(disagreement, 1 - NAPA_FADE_AGREEMENT, 1 + NAPA_FADE_AGREEMENT));
        /* Bright clipping can shrink black regions by different amounts on different pixel phases.
         * Independent payload edges can corroborate the outward correction even when the sides disagree. */
        const int check_clipped_payload = q->final_lv.white >= 250 && q->final_lv.black > 4 && delta > 0 && enough_bias > 0;
        /* The border also looks narrow when the artwork's border simply is not one cell wide. A real tone bias
         * shows up at the payload's edges by the same amount; keep the correction only as far as they agree. */
        double payload_delta = 0;
        /* A bowed tag's payload lines aren't on the straight grid this measures against, so it isn't asked. */
        vec2 bowed[4];
        double bow = 0;
        memcpy(bowed, q->curved, sizeof bowed);
        if (signed_area(bowed) < 0) { vec2 swap = bowed[1]; bowed[1] = bowed[3]; bowed[3] = swap; }
        for (int k = 0; k < 4; k++) {
            const double span = vec_length(bowed[k].x - q->finer[k].x, bowed[k].y - q->finer[k].y);
            if (span > bow) bow = span;
        }
        if ((share > 0 || check_clipped_payload) && bow < NAPA_CURVED_TAG_MIN &&
            payload_bias(&det->fam, rview, q->finer, q->final_lv.black, q->final_lv.white, &payload_delta)) {
            const double agreement = fade(payload_delta / delta, 0.25, 0.75);
            double s_agree = share * agreement;
            if (check_clipped_payload) {
                const double clip_override = enough_bias * fade(payload_delta / delta, 0.75, 1.0);
                if (clip_override > s_agree) s_agree = clip_override;
            }
            share = s_agree;
            if (!clipped) c->payload_agreement = agreement;
        }
        if (share > 0) {
            vec2 grown[4];
            napa_detection d3;
            grow_quad(q->finer, share * delta, grown);
            if (decode_adjusted_quad(det, rview, grown, policy->decode_params, &d3, NULL, &q->final_lv.compact) &&
                within_bit_limit(policy, d3.hamming) && d3.id == q->d.id &&
                (!policy->piece || q->d.hamming > det->fam.piece_hamming || d3.hamming <= det->fam.piece_hamming)) {
                q->d = d3;
                c->measured_bias = delta;
                c->whole_share = share;
                if (clipped) c->accepted_clip = 1;
                else c->edge_shift = share * delta;
            }
        }
    }
    if (signed_area(q->alternative) < 0) { vec2 t = q->alternative[1]; q->alternative[1] = q->alternative[3]; q->alternative[3] = t; }
    double alternate_move = 0;
    for (int k = 0; k < 4; k++) alternate_move += fabs(q->alternative[k].x - q->finer[k].x) + fabs(q->alternative[k].y - q->finer[k].y);
    if (!q->cut && alternate_move > 0.02 && q->final_lv.white < 250 && q->final_lv.black > 4) {
        napa_detection refined;
        double alternative_border[4];
        /* The fits share the same biased edge location, so they share its correction. */
        if (c->edge_shift != 0) grow_quad(q->alternative, c->edge_shift, q->alternative);
        if (decode_adjusted_quad(det, rview, q->alternative, policy->decode_params, &refined, alternative_border,
                                 &q->final_lv.compact) &&
            refined.id == q->d.id && redecode_within_limits(det, policy, refined.hamming)) {
            double border_sum = 0;
            for (int k = 0; k < 4; k++) border_sum += alternative_border[k];
            if (!c->corrected_border || border_sum <= c->accepted_border_level) { q->d = refined; q->accepted_blur = 1; }
        }
    }
}

static void select_curve_geometry(napa_detector *det, const image_view *rview, const decode_policy *policy,
                                    refined_quad *q, border_correction *c) {
    c->curve_span = 0;
    c->near_frame = 0;
    {
        vec2 ordered[4];
        double clear_span = 0;
        memcpy(ordered, q->curved, sizeof ordered);
        if (signed_area(ordered) < 0) { vec2 swap = ordered[1]; ordered[1] = ordered[3]; ordered[3] = swap; }
        for (int k = 0; k < 4; k++) {
            c->corner_out[k] = !inside_frame(rview, q->finer[k]) || !inside_frame(rview, ordered[k]);
            c->near_frame |= c->corner_out[k];
        }
        for (int k = 0; k < 4; k++) {
            double span = vec_length(ordered[k].x - q->finer[k].x, ordered[k].y - q->finer[k].y);
            if (span > c->curve_span) c->curve_span = span;
            if (span > clear_span && !c->corner_out[k] && !c->corner_out[(k + 1) & 3] && !c->corner_out[(k + 3) & 3]) clear_span = span;
        }
        /* A side cut by the frame has no samples at its true end, so its curve is extrapolated. Believe it
         * only if a corner whose two sides both lie inside the frame shows the bow too. */
        if (clear_span >= NAPA_CURVED_TAG_MIN) c->near_frame = 0;
        /* A lens bows every side; one side bowing alone, by a large part of a cell, is a poor curve fit. */
        if (c->curve_span >= NAPA_CURVED_TAG_MIN) {
            double span[4], top = 0;
            int moved_corners = 0;
            for (int k = 0; k < 4; k++) {
                span[k] = vec_length(ordered[k].x - q->finer[k].x, ordered[k].y - q->finer[k].y);
                if (span[k] > top) top = span[k];
            }
            for (int k = 0; k < 4; k++) moved_corners += span[k] >= NAPA_BOW_MIN_SHARE * top;
            if (moved_corners < 3 && top > NAPA_BOW_LOPSIDED_CELLS * q->cell) c->curve_span = 0;
        }
    }
    if (q->cut) c->near_frame = 1; /* cut sides were measured from their inner edges */
    if (c->near_frame) c->curve_span = 0;
    if (!q->cut && q->lens_ok) {
        napa_detection proposal;
        double lens_bias = c->measured_bias;
        if (lens_bias == 0 && q->final_lv.white < 250 && c->bias_estimate >= NAPA_LOCAL_BIAS_MIN && c->bias_estimate < 1.5) lens_bias = c->bias_estimate;
        if (signed_area(q->lens_quad) < 0) { vec2 swap = q->lens_quad[1]; q->lens_quad[1] = q->lens_quad[3]; q->lens_quad[3] = swap; }
        if (lens_bias != 0) grow_quad(q->lens_quad, lens_bias, q->lens_quad);
        if (decode_quad(det, rview, q->lens_quad, policy->decode_params, 0, &proposal, NULL, NULL, NULL) &&
            within_bit_limit(policy, proposal.hamming) && proposal.id == q->d.id && proposal.hamming <= q->d.hamming &&
            (!policy->shadow || proposal.hamming == 0) && (!policy->piece || proposal.hamming <= det->fam.piece_hamming)) {
            q->d = proposal;
            c->near_frame = 1, c->curve_span = 0; /* no later step should move these corners */
        }
    }
    /* The final profile points precede these corrections, so keep any later geometry winner. */
    if (!q->cut && !c->corrected_border && !c->accepted_clip && !q->accepted_blur) {
        if (signed_area(q->curved) < 0) {
            vec2 swap = q->curved[1]; q->curved[1] = q->curved[3]; q->curved[3] = swap;
        }
        double curve_move = 0;
        for (int k = 0; k < 4; k++)
            curve_move += fabs(q->curved[k].x - q->finer[k].x) + fabs(q->curved[k].y - q->finer[k].y);
        if (curve_move > 0.02 && !c->near_frame) {
            napa_detection proposal;
            if (c->edge_shift != 0) grow_quad(q->curved, c->edge_shift, q->curved);
            if (decode_quad(det, rview, q->curved, policy->decode_params, 0, &proposal, NULL, NULL, NULL) &&
                proposal.id == q->d.id && proposal.hamming <= q->d.hamming &&
                redecode_within_limits(det, policy, proposal.hamming))
                q->d = proposal;
        }
    }
}

static int polish_decoded_corners(napa_detector *det, const image_view *rview, const decode_policy *policy,
                                    refined_quad *q, border_correction *c) {
    const int W = det->fam.width;
    if (!q->cut) {
        vec2 local[4];
        double mx = 0, my = 0, side = 0;
        for (int k = 0; k < 4; k++) {
            local[k].x = q->d.corners[2 * k], local[k].y = q->d.corners[2 * k + 1];
            mx += 0.25 * local[k].x, my += 0.25 * local[k].y;
        }
        for (int k = 0; k < 4; k++)
            side += 0.25 * vec_length(local[(k + 1) & 3].x - local[k].x, local[(k + 1) & 3].y - local[k].y);
        const double one_cell = side / W;
        int moved = 0;
        vec2 start[4];
        memcpy(start, local, sizeof start);
        /* Sides that disagree about the border's width set aside the correction for the whole tag, as on a
         * bowed one. A large narrowing still says how far the half level sits from the edge; widening is blur. */
        /* How much each reason to refit applies, from 0 to 1, so a tag near a limit moves part of the way. */
        double straight_weight = 0;
        if (c->whole_share < 1 && q->final_lv.white < 250 && c->bias_estimate < 1.5) {
            /* An actual narrow border can make the unshifted edges look wrong if the rejected bias
             * is added back here. Carry the payload's evidence into the local refit too. */
            straight_weight = c->payload_agreement * (1 - c->whole_share) * fade(c->bias_estimate, NAPA_LOCAL_BIAS_MIN - NAPA_FADE_BIAS, NAPA_LOCAL_BIAS_MIN + NAPA_FADE_BIAS) * fade(1.5 - c->bias_estimate, 0, 0.2) *
                              (1 - fade(q->side_widths_seen[0], NAPA_LOCAL_MAX_WIDTH_RATIO - NAPA_FADE_WIDTH_RATIO, NAPA_LOCAL_MAX_WIDTH_RATIO + NAPA_FADE_WIDTH_RATIO));
            if (straight_weight > 0 && c->measured_bias == 0) c->measured_bias = c->bias_estimate;
        }
        const double bowed_weight = c->near_frame || c->curve_span > NAPA_LOCAL_MAX_BOW ? 0 : fade(c->curve_span, NAPA_CURVED_TAG_MIN - NAPA_FADE_BOW, NAPA_CURVED_TAG_MIN + NAPA_FADE_BOW);
        /* Straight tags whose whole-tag correction stood are already right. */
        const int refittable = !c->near_frame && (bowed_weight > 0 || straight_weight > 0);
        for (int k = 0; k < 4; k++) {
            vec2 fitted;
            corner_sides sides;
            if (c->corner_out[k]) continue;
            if (refittable && measure_corner_sides(start, k, one_cell, &sides)) {
                double weight = bowed_weight;
                if (weight < 1 && straight_weight > 0) {
                    const double disagree = straight_weight * fade(corner_sides_offset(rview, start[k], &sides, one_cell, c->measured_bias), NAPA_LOCAL_EDGE_DISAGREE - NAPA_FADE_EDGE, NAPA_LOCAL_EDGE_DISAGREE + NAPA_FADE_EDGE);
                    if (disagree > weight) weight = disagree;
                }
                if (weight > 0 && refit_corner(rview, start[k], &sides, one_cell, c->measured_bias, q->edge_w, &fitted)) {
                    const double dx = fitted.x - start[k].x, dy = fitted.y - start[k].y;
                    /* A small local move can still correct a bowed edge; fade it as bow confidence falls. */
                    const double move_weight = fade(vec_length(dx, dy), NAPA_LOCAL_MIN_MOVE - NAPA_FADE_MOVE, NAPA_LOCAL_MIN_MOVE + NAPA_FADE_MOVE);
                    weight *= bowed_weight + (1 - bowed_weight) * move_weight;
                    if (weight > 0) local[k].x = start[k].x + weight * dx, local[k].y = start[k].y + weight * dy, moved = 1;
                    continue;
                }
                if (weight > 0 && bowed_weight < 1) continue;
            }
            if (c->curve_span < NAPA_CURVED_TAG_MIN) continue;
            double px = q->d.corners[2 * k], py = q->d.corners[2 * k + 1], norm = vec_length(px - mx, py - my);
            double ux = (px - mx) / norm, uy = (py - my) / norm;
            vec2 prev = local[(k + 3) & 3], next = local[(k + 1) & 3];
            double ax = next.x - px, ay = next.y - py, bx = prev.x - px, by = prev.y - py;
            double al = vec_length(ax, ay), bl = vec_length(bx, by);
            ax /= al, ay /= al, bx /= bl, by /= bl;
            double white = sample_bilinear(rview, px + 0.2 * one_cell * ux - one_cell * ax, py + 0.2 * one_cell * uy - one_cell * ay);
            double white2 = sample_bilinear(rview, px + 0.2 * one_cell * ux - one_cell * bx, py + 0.2 * one_cell * uy - one_cell * by);
            if (white2 > white) white = white2;
            double inside = sample_bilinear(rview, px - one_cell * ux, py - one_cell * uy);
            if (sample_bilinear(rview, px + one_cell * ux, py + one_cell * uy) >= 0.5 * (inside + white)) continue;
            double nx = px, ny = py;
            if (refine_x_corner(rview, &nx, &ny) && vec_length(nx - px, ny - py) < 3.0) local[k].x = nx, local[k].y = ny, moved = 1;
        }
        napa_detection polished;
        if (moved && q->edge_w <= NAPA_POLISH_MAX_EDGE_CELLS * one_cell &&
            decode_quad(det, rview, local, policy->decode_params, 0, &polished, NULL, NULL, NULL) &&
            polished.id == q->d.id && polished.hamming <= q->d.hamming) q->d = polished;
    }
    if (!q->cut) {
        tone_measure tone;
        int measured = tone_measure_tag(det, rview, &q->d, det->align_corners ? q->side_widths_seen[1] : q->edge_w, det->align_corners, &tone);
        if (measured < 0) return -2;
        if (measured) {
            vec2 sized[4], aligned[4];
            napa_detection redone;
            if (tone_corrected_quad(&q->d, &tone, sized) &&
                decode_quad(det, rview, sized, policy->decode_params, 0, &redone, NULL, NULL, NULL) &&
                redone.id == q->d.id && redone.hamming <= q->d.hamming) q->d = redone;
            if (det->align_corners && tone_aligned_quad(rview, &q->d, &tone, aligned) &&
                decode_quad(det, rview, aligned, policy->decode_params, 0, &redone, NULL, NULL, NULL) &&
                redone.id == q->d.id && redone.hamming <= q->d.hamming) q->d = redone;
        }
    }
    return 0;
}

typedef struct {
    refined_quad q;
    candidate_fit fit;
    vec2 second;
    uint64_t code;
    refinement_result status;
    int provisional;
} refine_attempt;

/* Run the coarse-to-fine side refinement and confirming decode on one image view (either the raw frame or a
 * tone-linearized patch) without mutating the caller's fit. */
static void refine_view_attempt(napa_detector *det, const image_view *rview, const decode_policy *policy,
                                const candidate_fit *fit_in, refine_attempt *att, pass_timer *timer) {
    const int W = det->fam.width;
    const double cells = det->fam.cells;
    att->fit = *fit_in;
    att->q.edge_w = att->fit.edge_w;
    att->q.lv = att->fit.lv;
    att->q.cell = 0;
    for (int k = 0; k < 4; k++) {
        double ex = att->fit.fine[(k + 1) & 3].x - att->fit.fine[k].x;
        double ey = att->fit.fine[(k + 1) & 3].y - att->fit.fine[k].y;
        att->q.cell += sqrt(ex * ex + ey * ey) / (4.0 * W);
    }
    /* Coarse-to-fine: shrink the symmetric window to the previous pass's resolution, but
     * never below the measured edge width, so the whole ramp stays inside it. */
    int ok = 1;
    for (int pass = 0; pass < 5; pass++) {
        double step = 2.0 * att->fit.reach / 14.0;
        double next = 1.5 * step;
        if (next < 1.5) next = 1.5;
        if (next < 1.25 * att->q.edge_w) next = 1.25 * att->q.edge_w;
        /* ...but within half a cell, so the window never reaches the next payload edge. */
        if (next > 0.45 * att->q.cell && 0.45 * att->q.cell >= 1.0) next = 0.45 * att->q.cell;
        if (pass > 0 && (next >= 0.9 * att->fit.reach || step <= 0.35)) break;
        att->fit.reach = next;
        ok = fit_sides(rview, att->fit.fine, att->q.finer, att->fit.reach, att->fit.reach,
                       policy->params->min_contrast, 0, 8, &att->q.edge_w, &att->q.lv, cells,
                       &att->fit.frame_sides);
        if (!ok) break;
        memcpy(att->fit.fine, att->q.finer, sizeof att->fit.fine);
    }
    /* One more pass at the converged window, re-centred on the last estimate, with every edge sample. */
    att->q.lens_ok = 0;
    att->q.side_widths_seen[0] = 1; att->q.side_widths_seen[1] = 0;
    att->q.accepted_blur = 0;
    /* Undersized and small (<1.8 px/cell) tags keep the pre-crossing centre-of-mass sides from the same final pass:
     * when half-cell crossing probes drift into neighbouring payload cells and fail to decode cleanly, reading
     * through centred recovers both the decode and un-drifted corners without a second pass. */
    vec2 centred[4];
    const int undersized = policy->bit_limit >= 0;
    const int read_centred = undersized || att->q.cell < NAPA_SMALL_CELL_PX;
    if (ok) {
        if (read_centred)
            ok = fit_sides_alternate_centred(rview, att->fit.fine, att->q.finer, att->fit.reach, att->fit.reach,
                                             policy->params->min_contrast, 0, NAPA_FINAL_POINTS, &att->q.edge_w,
                                             &att->q.lv, cells, att->q.alternative, att->q.curved, att->q.lens_quad,
                                             &att->q.lens_ok, att->q.side_widths_seen, &att->fit.frame_sides, centred);
        else
            ok = fit_sides_alternate(rview, att->fit.fine, att->q.finer, att->fit.reach, att->fit.reach,
                                     policy->params->min_contrast, 0, NAPA_FINAL_POINTS, &att->q.edge_w,
                                     &att->q.lv, cells, att->q.alternative, att->q.curved, att->q.lens_quad,
                                     &att->q.lens_ok, att->q.side_widths_seen, &att->fit.frame_sides);
    }
    PROF_MARK(PROF_REFINE);
    if (!ok) {
        att->status = REFINE_FIT_FAILED;
        return;
    }

    att->q.final_lv.black = 255; att->q.final_lv.white = 0;
    att->q.final_lv.has_model = 0; att->q.final_lv.model_pending = 0;
    att->code = 0;
    att->second = att->q.finer[1];
    /* An aligned preliminary read has already estimated the shared pixel
     * mixtures without a dictionary. Its measured bits can label the refined
     * samples. On other weak reads fit binary levels to the native pixels. */
    /* A lone uncertain cell on a tilted preliminary grid should be
     * measured anew. Axis-aligned sides share their pixel phase. */
    int aligned_single = 1;
    if (policy->params->min_tag_px < 16 && fit_in->early.hamming == 1 &&
        fit_in->early.hamming > policy->decode_params->max_hamming) {
        for (int k = 0; k < 4; k++) {
            vec2 a = fit_in->fine[k], b = fit_in->fine[(k + 1) & 3];
            if (fmin(fabs(b.x - a.x), fabs(b.y - a.y)) >= 1) aligned_single = 0;
        }
    }
    const int reliable_compact_seed = policy->params->min_tag_px < 16 && det->fam.nbits == 36 && aligned_single &&
        fit_in->early.hamming <= det->fam.recommended_hamming && fit_in->lv.all_border_dark && fit_in->lv.supported_word;
    /* Low-certainty disagreements on a complete compact rim need not
     * discard contrast calibration. Above the caller's bit limit, its
     * measured word supplies the labels as the geometry is refined. */
    int weak = fit_in->early.hamming > policy->decode_params->max_hamming &&
        !fit_in->lv.compact_grid && !reliable_compact_seed;
    sample_support support = SAMPLE_NORMAL;
    if (weak) support = SAMPLE_WEAK;
    else if (fit_in->early.hamming == 0) support = SAMPLE_EXACT_SEED;
    else if (fit_in->lv.supported_word)
        support = fit_in->early.hamming <= policy->decode_params->max_hamming ? SAMPLE_SUPPORTED_SEED : SAMPLE_PROVISIONAL_SEED;
    if (weak && policy->piece && policy->params->min_tag_px < 16 && cells == 8) {
        const double rough_area = fabs(signed_area(fit_in->fine));
        const double refined_area = fabs(signed_area(att->q.finer));
        /* At the two-pixel area boundary a subpixel change in fitted side
         * length can switch reconstruction models. An already resolved piece
         * keeps direct samples within one row of payload cells of that boundary. */
        if (rough_area >= 2 * cells * cells && refined_area >= 2 * cells * cells - cells)
            support = SAMPLE_WEAK_RESOLVED;
    }
    const uint64_t *prior = &fit_in->early_code;
    if (fit_in->early.hamming >= det->fam.max_hamming) prior = NULL;
    const int repair = policy->bit_limit < 0 && !policy->shadow && !policy->piece &&
        !fit_in->lv.all_border_dark && weak && att->q.cell >= 2 &&
        (policy->params->min_tag_px >= 16 || (!det->has_camera_gamma && !lens_bends(rview, att->q.finer))) &&
        policy->decode_params->max_hamming < det->fam.recommended_hamming;
    int decoded_ = decode_sampled_quad(det, rview, att->q.finer, policy->decode_params, 0, &att->q.d,
                                       att->q.side_level, &att->q.final_lv, &att->code, prior,
                                       &fit_in->lv, support,
                                       repair ? SAMPLE_PROVISIONAL_REPAIR : SAMPLE_CALLER_LIMIT, &fit_in->lv.compact);
    if (decoded_ && (!within_bit_limit(policy, att->q.d.hamming) ||
                     (policy->bit_limit == 1 && (att->q.d.hamming > 0 || att->fit.early.hamming == 0) &&
                      att->q.d.id != att->fit.early.id)))
        decoded_ = 0;
    const int pending = decoded_ && repair && att->q.d.hamming > policy->decode_params->max_hamming;
    if (pending) decoded_ = 0;
    /* The ordinary fit may fail decoding (or leave a 1-bit error on an undersized tag) because its edge levels were
     * mixed by blur. Try the independent-light alternate before falling back to centre-of-mass sides. */
    if ((!decoded_ || (undersized && att->q.d.hamming > 0)) && !att->fit.frame_sides && att->q.lv.has_model) {
        vec2 alt_q[4];
        memcpy(alt_q, att->q.alternative, sizeof alt_q);
        int alternative_ok = rview->invert || fit_independent_alternate(rview, att->fit.fine, alt_q,
                                    att->fit.reach, policy->params->min_contrast, cells, &att->q.lv);
        if (alternative_ok) {
            if (signed_area(alt_q) < 0) {
                vec2 t = alt_q[1]; alt_q[1] = alt_q[3]; alt_q[3] = t;
            }
            double move = 0;
            for (int k = 0; k < 4; k++)
                move += fabs(alt_q[k].x - att->q.finer[k].x) + fabs(alt_q[k].y - att->q.finer[k].y);
            napa_detection alt_d;
            double alt_side[4];
            edge_levels alt_lv = att->q.final_lv;
            uint64_t alt_code = 0;
            if (move > 0.02 &&
                decode_sampled_quad(det, rview, alt_q, policy->decode_params, 0, &alt_d, alt_side, &alt_lv,
                                    &alt_code, prior, &fit_in->lv, support, SAMPLE_CALLER_LIMIT,
                                    &fit_in->lv.compact) &&
                alt_d.id == att->fit.early.id && redecode_within_limits(det, policy, alt_d.hamming) &&
                (!decoded_ || alt_d.hamming < att->q.d.hamming)) {
                att->q.d = alt_d;
                memcpy(att->q.side_level, alt_side, sizeof alt_side);
                att->q.final_lv = alt_lv;
                att->code = alt_code;
                att->q.accepted_blur = 1;
                memcpy(att->q.finer, alt_q, sizeof att->q.finer);
                memcpy(att->q.alternative, alt_q, sizeof att->q.alternative);
                decoded_ = 1;
            }
        }
    }
    /* On small/undersized tags where midpoint crossing did not yield a clean decode, decode the same pass's
     * centre-of-mass sides instead. Non-undersized reads must confirm the early-decoded tag ID so loose hamming
     * budgets cannot switch IDs. */
    if (read_centred && (!decoded_ || (undersized && att->q.d.hamming > 0)) &&
        memcmp(centred, att->q.finer, sizeof centred) != 0) {
        napa_detection cd;
        double cside[4];
        edge_levels clv = att->q.final_lv;
        uint64_t ccode = 0;
        vec2 rep[4];
        memcpy(rep, centred, sizeof rep);
        int cok = decode_sampled_quad(det, rview, rep, policy->decode_params, 0, &cd, cside, &clv,
                                      &ccode, prior, NULL, support, SAMPLE_CENTRED, &fit_in->lv.compact);
        if (cok && (!within_bit_limit(policy, cd.hamming) ||
                    (!undersized && cd.id != att->fit.early.id) ||
                    (policy->bit_limit == 1 && (cd.hamming > 0 || att->fit.early.hamming == 0) &&
                     cd.id != att->fit.early.id)))
            cok = 0;
        if (cok && (!decoded_ || cd.hamming < att->q.d.hamming)) {
            att->q.d = cd;
            memcpy(att->q.side_level, cside, sizeof cside);
            att->q.final_lv = clv;
            att->code = ccode;
            memcpy(att->q.finer, rep, sizeof att->q.finer);
            memcpy(att->q.alternative, rep, sizeof att->q.alternative);
            memcpy(att->q.curved, rep, sizeof att->q.curved);
            att->q.lens_ok = 0;
            /* The reported quad is now centred: compare its corner 1 before decoding, so a cut side is only
             * remapped when decoding really reversed the winding. */
            att->second = centred[1];
            decoded_ = 1;
        }
    }
    /* A provisional word can guide border correction. It must still pass
     * the caller's limit before the result is returned. */
    att->provisional = pending && !decoded_;
    if (pending) decoded_ = 1;
    PROF_MARK(PROF_DECODE2);
    att->status = decoded_ ? REFINE_ACCEPTED : REFINE_DECODE_FAILED;
}

/* A long sharp border can bow farther from its chord than the converged gradient
 * window. On each integer row (or column for shallow sides), locate the native
 * light-to-dark crossing. A complete border gives equally spaced observations,
 * so the least-squares basis is the discrete orthogonal polynomial sequence. */
enum { RASTER_SIDE_SAMPLES = 1024 };

typedef struct {
    int vertical;
    double center, scale, coeff[5], beta[5];
} raster_curve;

static double raster_value(const raster_curve *s, double along, double *slope) {
    const double u = (along - s->center) * s->scale;
    const double *c = s->coeff;
    *slope = (((4 * c[4] * u + 3 * c[3]) * u + 2 * c[2]) * u + c[1]) * s->scale;
    return (((c[4] * u + c[3]) * u + c[2]) * u + c[1]) * u + c[0];
}

/* A binary scanline brackets the border to half a pixel on either side.
 * Bound the slope with the first and last observations, then tighten each
 * bound with whichever two pixels violate it most. The midpoint of the two
 * feasible limiting lines is itself feasible, including on digital plateaus. */
static int binary_line(const double *y, int n, double c[5]) {
    double slope_sum = 0, intercept_sum = 0;
    for (int end = -1; end <= 1; end += 2) {
        double slope = (y[n - 1] - y[0] + end) / (n - 1);
        for (int iter = 0;; iter++) {
            int low = 0, high = 0;
            double lo = y[0], hi = y[0];
            for (int i = 1; i < n; i++) {
                double offset = y[i] - slope * i;
                if (offset < lo) lo = offset, low = i;
                if (offset > hi) hi = offset, high = i;
            }
            if (hi - lo <= 1.000001) {
                slope_sum += slope;
                intercept_sum += 0.5 * (lo + hi);
                break;
            }
            if (iter == 16 || (high - low) * end >= 0) return 0;
            slope = (y[high] - y[low] - 1) / (high - low);
        }
    }
    double slope = 0.5 * slope_sum;
    c[0] = 0.5 * intercept_sum + 0.5 * (n - 1) * slope;
    c[1] = 0.5 * n * slope;
    c[2] = c[3] = c[4] = 0;
    return 1;
}

/* Discrete Remez exchange. A binary edge crossing says the true boundary lies anywhere between two
 * adjacent pixel centers. On shallow or nearly diagonal sides, ordinary least
 * squares follows the staircase. Fit the lowest-degree curve lying inside all
 * those intervals by exchanging the alternating extrema of its residual. */
static int fit_binary_edge(const double *sample, int n, double center, double scale,
                           int degree, double coefficients[5]) {
    int at[6], count = degree + 2;
    for (int j = 0; j < count; j++) at[j] = j * (n - 1) / (count - 1);
    for (int iter = 0; iter < 32; iter++) {
        /* Barycentric weights give the alternating error for these extrema. */
        double nodes[6], values[6], num = 0, den = 0;
        for (int j = 0; j < count; j++) nodes[j] = (at[j] - center) * scale;
        for (int j = 0; j < count; j++) {
            double w = 1;
            for (int k = 0; k < count; k++) if (k != j) w /= nodes[j] - nodes[k];
            num += w * sample[at[j]];
            den += j & 1 ? -w : w;
        }
        double amplitude = num / den;
        if (fabs(amplitude) > 0.500001) return 0;
        for (int j = 0; j <= degree; j++)
            values[j] = sample[at[j]] - (j & 1 ? -amplitude : amplitude);
        for (int k = 1; k <= degree; k++)
            for (int j = degree; j >= k; j--)
                values[j] = (values[j] - values[j - 1]) / (nodes[j] - nodes[j - k]);
        /* Convert the interpolating polynomial from divided differences to powers of u. */
        double c[5] = {0};
        c[0] = values[degree];
        for (int j = degree - 1; j >= 0; j--) {
            for (int k = degree - j; k > 0; k--) c[k] = c[k - 1] - nodes[j] * c[k];
            c[0] = values[j] - nodes[j] * c[0];
        }
        double largest = 0;
        int peak = 0;
        for (int i = 0; i < n; i++) {
            double u = (i - center) * scale;
            double err = sample[i] - ((((c[4] * u + c[3]) * u + c[2]) * u + c[1]) * u + c[0]);
            if (fabs(err) > fabs(largest)) {
                largest = err;
                peak = i;
            }
        }
        if (fabs(largest) <= fabs(amplitude) + 1e-6) {
            memcpy(coefficients, c, sizeof c);
            return 1;
        }
        int j = 0;
        while (j < count && at[j] < peak) j++;
        /* Exchange the extremum of matching sign, preserving alternation. */
        int same = ((largest > 0) == (amplitude > 0)) != (j & 1);
        if (!j && !same) {
            memmove(at + 1, at, (size_t)(count - 1) * sizeof *at);
            at[0] = peak;
        } else if (j == count && same) {
            memmove(at, at + 1, (size_t)(count - 1) * sizeof *at);
            at[count - 1] = peak;
        } else {
            at[same ? j : j - 1] = peak;
        }
    }
    return 0;
}

static int raster_side(const image_view *im, vec2 a, vec2 b, double cells,
                       double black, double white, raster_curve *s) {
    double ax = a.x, ay = a.y, bx = b.x, by = b.y;
    s->vertical = fabs(b.y - a.y) > fabs(b.x - a.x);
    if (s->vertical) {
        ax = a.y, ay = a.x;
        bx = b.y, by = b.x;
    }
    /* The input has positive signed area. On vertical sides the exchanged axes
     * reverse the winding. dir points from the quiet zone into the black ink. */
    int dir = (bx > ax) != s->vertical ? 1 : -1;
    if (bx < ax) {
        double t = ax;
        ax = bx, bx = t;
        t = ay;
        ay = by, by = t;
    }
    double span = bx - ax, cell = span / cells;
    if (span < NAPA_FINAL_POINTS || cell < 4 || white - black < 1) return 0;
    int first = (int)ceil(ax + cell * 0.5), last = (int)floor(bx - cell * 0.5);
    /* Bound work on very large images while keeping the sample grid uniform. */
    int step = 1 + (last - first) / RASTER_SIDE_SAMPLES;
    int n = (last - first) / step + 1;
    if (n < 16) return 0;
    last = first + (n - 1) * step;
    s->center = 0.5 * (first + last);
    s->scale = 2.0 / (n * step);
    for (int k = 0; k < 5; k++)
        s->beta[k] = k ? (1.0 - (double)(k * k) / (n * n)) * (k * k) / (4.0 * k * k - 1.0) : 0;
    double norm[5] = {0}, sum[5] = {0}, yy = 0, sample[RASTER_SIDE_SAMPLES];
    int binary = 1;
    double mid = 0.5 * (white + black);
    if (im->invert) mid = 255 - mid;
    const int stride = s->vertical ? 1 : im->stride;
    const int limit = s->vertical ? im->w : im->h;
    if (first < 0 || last >= (s->vertical ? im->h : im->w)) return 0;
    const double line_slope = (by - ay) / span;
    int across = (int)(ay + (first - ax) * line_slope);
    const int increasing = im->invert;
    for (int i = 0; i < n; i++) {
        const int along = first + i * step;
        const double line = ay + (along - ax) * line_slope;
        const int lo = (int)floor(line - cell), hi = (int)ceil(line + cell);
        if (lo < 2 || hi >= limit - 2 || across < lo || across > hi) return 0;
        const uint8_t *row = s->vertical ? im->p + (size_t)along * im->stride : im->p + along;
        while (across > lo && across < hi && ((row[(size_t)across * stride] < mid) != increasing)) across -= dir;
        while (across > lo && across < hi && ((row[(size_t)(across + dir) * stride] >= mid) != increasing)) across += dir;
        if (across <= lo || across >= hi) return 0;
        int light = row[(size_t)across * stride], dark = row[(size_t)(across + dir) * stride];
        double contrast = white - black;
        int outside = row[(size_t)(across - dir) * stride], inside = row[(size_t)(across + 2 * dir) * stride];
        /* Coverage treats each pixel as a mixture of two plateaus. Keep the
         * inferred coverage error below 0.05 pixel at both ends of the ramp. */
        int observed_white = increasing ? 255 - outside : outside;
        int observed_black = increasing ? 255 - inside : inside;
        if (fabs(observed_white - white) + fabs(observed_black - black) > 0.05 * contrast || light == dark) return 0;
        /* The sum of the two mixed pixels estimates their combined light coverage. */
        double coverage = (light + dark - 2.0 * inside) / (outside - inside);
        double y = across + dir * (coverage - 0.5) - line;
        binary &= light == outside && dark == inside;
        sample[i] = y;
        double u = (along - s->center) * s->scale, prev = 0, cur = 1;
        for (int k = 0; k < 5; k++) {
            norm[k] += cur * cur;
            sum[k] += y * cur;
            double next = u * cur - s->beta[k] * prev;
            prev = cur, cur = next;
        }
        yy += y * y;
    }
    for (int k = 0; k < 5; k++) {
        s->coeff[k] = sum[k] / norm[k];
        yy -= sum[k] * s->coeff[k];
    }
    if (yy > 0.25 * n) return 0; /* deviations exceed native-pixel quantization */
    /* Keep higher orders only when their energy exceeds digitization noise. */
    for (int k = 4; k >= 2; k--) {
        if (sum[k] * s->coeff[k] > 3.0 * log(n) * fmax(yy / n, 1e-4)) break;
        s->coeff[k] = 0;
    }
    /* Convert the discrete orthogonal coefficients to powers of normalized position. */
    double *c = s->coeff;
    c[0] -= s->beta[1] * c[2] - s->beta[1] * s->beta[3] * c[4];
    c[1] -= (s->beta[1] + s->beta[2]) * c[3];
    c[2] -= (s->beta[1] + s->beta[2] + s->beta[3]) * c[4];
    if (binary && !binary_line(sample, n, c)) {
        for (int degree = 2; degree <= 4; degree++)
            if (fit_binary_edge(sample, n, 0.5 * (n - 1), 2.0 / n, degree, s->coeff)) break;
    }
    /* A short occlusion can dominate a high-order extrapolation at a
     * corner while leaving a small mean residual. Require support along
     * the entire visible edge at native pixel precision. */
    for (int i = 0; i < n; i++) {
        double u = (first + i * step - s->center) * s->scale;
        double pred = (((c[4] * u + c[3]) * u + c[2]) * u + c[1]) * u + c[0];
        if (fabs(pred - sample[i]) > 0.500001) return 0;
    }
    s->coeff[0] += ay + (s->center - ax) * line_slope;
    s->coeff[1] += line_slope / s->scale;
    return 1;
}

static int raster_quad(const image_view *im, vec2 q[4], double cells, const edge_levels *lv) {
    raster_curve sides[4];
    int bowed = 0;
    for (int k = 0; k < 4; k++) {
        if (!raster_side(im, q[k], q[(k + 1) & 3], cells, lv->black, lv->white, &sides[k])) return 0;
        /* On [-1, 1] the chord midpoint minus the curve midpoint is c2 + c4. */
        bowed |= fabs(sides[k].coeff[2] + sides[k].coeff[4]) > NAPA_CURVED_TAG_MIN;
    }
    if (!bowed) return 0;
    for (int k = 0; k < 4; k++) {
        vec2 p = q[k];
        for (int iter = 0; iter < 6; iter++) {
            double f[2], gx[2], gy[2];
            for (int j = 0; j < 2; j++) {
                raster_curve *s = &sides[(k + 3 + j) & 3];
                double slope, val = raster_value(s, s->vertical ? p.y : p.x, &slope);
                f[j] = (s->vertical ? p.x : p.y) - val;
                gx[j] = s->vertical ? 1 : -slope;
                gy[j] = s->vertical ? -slope : 1;
            }
            if (fabs(f[0]) + fabs(f[1]) < 1e-6) break;
            double cross = gx[0] * gy[1] - gx[1] * gy[0];
            if (fabs(cross) < 0.2 || iter == 5) return 0;
            p.x -= (f[0] * gy[1] - f[1] * gy[0]) / cross;
            p.y -= (gx[0] * f[1] - gx[1] * f[0]) / cross;
            if (!inside_frame(im, p) || fabs(p.x - q[k].x) + fabs(p.y - q[k].y) > 2.0 / (cells * sides[k].scale)) return 0;
        }
        q[k] = p;
    }
    return 1;
}

/* Each visible crossing of a printed ink edge constrains one coordinate of
 * the inverse homography. Collect the crossings once, in native pixels. */
enum { CLIP_GRID = 8, CLIP_STEPS = 320, CLIP_REACH = 8 };
typedef struct {
    double x, y, strength, line, scale;
    int axis;
} rim_crossing;

typedef struct {
    const image_view *view;
    double H[9], cx, cy, radius, midpoint, contrast;
    rim_crossing points[CLIP_STEPS];
    int count;
} clipped_rim;

static vec2 rim_position(const clipped_rim *rim, int axis, double line, double along) {
    return project(rim->H, axis ? along : line, axis ? line : along);
}

/* Scan across the edge at integer rows or columns, whichever is closer to
 * perpendicular. Keep the nearest native level crossing with the expected
 * polarity and a gradient consistent with the direction of this segment. */
static void collect_rim_segment(clipped_rim *rim, int axis, double line, double from, double to, int light_before) {
    const image_view *view = rim->view;
    vec2 a = rim_position(rim, axis, line, from), b = rim_position(rim, axis, line, to);
    int vertical = fabs(b.y - a.y) > fabs(b.x - a.x);
    double t0 = vertical ? a.y : a.x, t1 = vertical ? b.y : b.x;
    double z0 = vertical ? a.x : a.y, z1 = vertical ? b.x : b.y;
    double length = fabs(t1 - t0);
    if (!(length > 1.5 && length < 256)) return;
    double slope = (z1 - z0) / (t1 - t0);
    vec2 offset = rim_position(rim, axis, line + .01, (from + to) * .5);
    double normal_scale = ((vertical ? offset.x : offset.y) - z0 - slope * ((vertical ? offset.y : offset.x) - t0)) * 100;
    double scale = fabs(normal_scale);
    if (!(scale > 3 && scale < 300)) return;
    double width = fmin(CLIP_REACH, fmax(2, scale / 15));
    int polarity = (((normal_scale > 0) == light_before) != view->invert) ? 1 : -1;
    int along = vertical ? view->h : view->w, across = vertical ? view->w : view->h;
    ptrdiff_t dt = vertical ? view->stride : 1, dz = vertical ? 1 : view->stride;
    /* Close to a corner, two blurred edges contribute to the same gradient. */
    double trim = fmin(length * .28, 1.7);
    double first = fmax(1, ceil(fmin(t0, t1) + trim)), last = fmin(along - 2, floor(fmax(t0, t1) - trim));
    if (!(first <= last)) return;
    int span = (int)(last - first), step = 1 + span / 24;
    for (int i = 0; i <= span && rim->count < CLIP_STEPS; i += step) {
        int t = (int)first + i;
        double predicted = z0 + (t - t0) * slope;
        double lo = fmax(0, floor(predicted - width)), hi = fmin(across - 2, floor(predicted + width));
        if (!(lo <= hi)) continue;
        double nearest = width + 1, observed = 0, strength = 0;
        for (int j = (int)lo; j <= (int)hi; j++) {
            const uint8_t *p = view->p + (size_t)t * dt + (size_t)j * dz;
            double gradient = p[0] - p[dz];
            if (gradient * polarity <= 3 || (p[0] - rim->midpoint) * polarity < 0 ||
                (rim->midpoint - p[dz]) * polarity < 0) continue;
            double f = (p[0] - rim->midpoint) / gradient, position = j + f;
            /* A sharp pixel records area coverage. When the surrounding
             * samples reach both plateaus, integrate the two crossing pixels. */
            if (j > 0 && j + 2 < across && fabs(gradient) > .4 * rim->contrast) {
                double left = p[-dz], right = p[2 * dz], difference = left - right;
                if (difference * polarity > .94 * rim->contrast && (p[0] - right) * polarity >= 0 &&
                    (left - p[dz]) * polarity >= 0)
                    position = j - .5 + (p[0] + p[dz] - 2 * right) / difference;
            }
            double tangent = (1 - f) * (p[dt] - p[-dt]) + f * (p[dz + dt] - p[dz - dt]);
            double deviation = tangent / (2 * gradient) - slope, distance = fabs(position - predicted);
            if (fabs(deviation) >= .55 || distance >= nearest) continue;
            nearest = distance;
            observed = position;
            strength = fabs(gradient) * (1 - deviation * deviation / (.55 * .55));
        }
        if (strength == 0) continue;
        rim->points[rim->count++] = (rim_crossing){((vertical ? observed : t) - rim->cx) / rim->radius,
            ((vertical ? t : observed) - rim->cy) / rim->radius, strength, line, scale, axis};
    }
}

/* Along each grid line, use transitions attached to the black rim. The
 * first white cell may sit several cells in when the payload touches the
 * border. Adjacent cells with the same transition share one segment. */
static void collect_ink_edges(clipped_rim *rim, const int light[64], int axis) {
    for (int k = 1; k < CLIP_GRID; k++) {
        int signs[8] = {0};
        for (int t = 1; t <= 6; t++) {
            int before = axis ? (k - 1) * 8 + t : t * 8 + k - 1;
            int after = axis ? k * 8 + t : t * 8 + k;
            signs[t] = light[before] - light[after];
        }
        if (k != 1 && k != 7) {
            int left = 1, right = 6;
            while (left < 6 && signs[left + 1] == signs[1]) left++;
            while (right > 1 && signs[right - 1] == signs[6]) right--;
            for (int t = left + 1; t < right; t++) {
                if (!signs[t]) continue;
                int first = signs[t] > 0 ? k : 1, stop = signs[t] > 0 ? 7 : k;
                for (int c = first; c < stop; c++) {
                    if (light[axis ? 8 * c + t : 8 * t + c]) { signs[t] = 0; break; }
                }
            }
        }
        int start = 1, sign = 0;
        for (int t = 1; t <= 7; t++) {
            if (sign == signs[t]) continue;
            if (sign) collect_rim_segment(rim, axis, k / 8.0, start / 8.0, t / 8.0, sign > 0);
            start = t;
            sign = signs[t];
        }
    }
}

/* A short visible sliver cannot establish a side's direction. Give it a
 * weak parallel constraint from the opposite edge, which still has a
 * measured span. Other crossing equations remain free to show perspective. */
static void rim_direction_prior(const clipped_rim *rim, int axis, double prior[2]) {
    double span[2], squared_strength = 0;
    int count[2] = {0};
    vec2 tangent[2];
    for (int end = 0; end < 2; end++) {
        vec2 a = rim_position(rim, axis, end, 0), b = rim_position(rim, axis, end, 1);
        double dx = b.x - a.x, dy = b.y - a.y, length = hypot(dx, dy);
        if (!(length > 1)) return;
        tangent[end] = (vec2){dx / length, dy / length};
        double lo = HUGE_VAL, hi = -HUGE_VAL;
        for (int i = 0; i < rim->count; i++) {
            const rim_crossing *p = &rim->points[i];
            if (p->axis != axis || p->line != end) continue;
            double location = rim->radius * (p->x * tangent[end].x + p->y * tangent[end].y);
            lo = fmin(lo, location);
            hi = fmax(hi, location);
            squared_strength += p->strength * p->strength;
            count[end]++;
        }
        span[end] = fmax(0, hi - lo);
    }
    int longer = span[1] > span[0], shorter = 1 - longer;
    if (count[longer] >= 3 && (count[shorter] < 3 || span[shorter] * CLIP_GRID < span[longer])) {
        /* An edge crossing half the ink contrast in one native pixel is
         * resolved even over a short span. Reserve the prior for broad ramps. */
        double gradient = sqrt(squared_strength / (count[0] + count[1]));
        double weight = fmin(gradient, fmax(0, rim->contrast * .5 - gradient)) * span[longer] * .5;
        prior[0] = weight * tangent[longer].x;
        prior[1] = weight * tangent[longer].y;
    }
}

static int fit_rim_crossings(const clipped_rim *rim, const vec2 seed[4], vec2 measured[4]) {
    if (rim->count < 12) return 0;
    double prior[2][2] = {{0}}, coeff[8] = {0};
    for (int axis = 0; axis < 2; axis++) rim_direction_prior(rim, axis, prior[axis]);
    /* A point on u = line satisfies (H0 - line*H2) . (x,y,1) = 0.
     * Reweight these cached equations in native pixels to suppress crossings
     * from neighbouring ink. No image samples are taken in this solve. */
    for (int pass = 0; pass < 5; pass++) {
        double system[8][9] = {{0}};
        for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++)
            system[6 + i][6 + j] = prior[0][i] * prior[0][j] + prior[1][i] * prior[1][j];
        for (int k = 0; k < rim->count; k++) {
            const rim_crossing *p = &rim->points[k];
            int base = 3 * p->axis, index[5] = {base, base + 1, base + 2, 6, 7};
            double row[5] = {p->x, p->y, 1, -p->line * p->x, -p->line * p->y};
            double weight = p->strength * p->scale;
            if (pass) {
                double z = 1 + coeff[6] * p->x + coeff[7] * p->y;
                double prediction = (coeff[base] * p->x + coeff[base + 1] * p->y + coeff[base + 2]) / z;
                double error = fabs(prediction - p->line) * p->scale;
                double cutoff = pass == 1 ? .80 : pass == 2 ? .48 : .30;
                if (error > cutoff) { double fraction = cutoff / error; weight *= fraction * fraction; }
            }
            weight *= weight;
            for (int i = 0; i < 5; i++) {
                double factor = row[i] * weight;
                for (int j = 0; j < 5; j++) system[index[i]][index[j]] += factor * row[j];
                system[index[i]][8] += factor * p->line;
            }
        }
        if (!solve_8x8(system, coeff)) return 0;
    }
    for (int k = 0; k < 4; k++) {
        double u = k == 1 || k == 2, v = k >= 2;
        double a = coeff[0] - u * coeff[6], b = coeff[1] - u * coeff[7];
        double c = coeff[3] - v * coeff[6], d = coeff[4] - v * coeff[7], det = a * d - b * c;
        double x = ((u - coeff[2]) * d - (v - coeff[5]) * b) / det;
        double y = (a * (v - coeff[5]) - c * (u - coeff[2])) / det;
        measured[k] = (vec2){rim->cx + rim->radius * x, rim->cy + rim->radius * y};
        if (!(hypot(measured[k].x - seed[k].x, measured[k].y - seed[k].y) < rim->radius * .5)) return 0;
    }
    return 1;
}

static NAPA_NOINLINE int measure_clipped_rim(const image_view *view, const family_layout *family,
                                             const candidate_fit *fit, vec2 measured[4]) {
    clipped_rim rim;
    vec2 seed[4];
    rim.view = view; rim.cx = rim.cy = rim.radius = 0; rim.count = 0;
    int partial = 0;
    for (int k = 0; k < 4; k++) {
        seed[k] = (vec2){fit->early.corners[2 * k], fit->early.corners[2 * k + 1]};
        partial |= !inside_frame(view, seed[k]);
        rim.cx += .25 * seed[k].x;
        rim.cy += .25 * seed[k].y;
    }
    if (!partial) return 0;
    double longest2 = 0;
    for (int k = 0; k < 4; k++) {
        vec2 a = seed[k], b = seed[(k + 1) & 3];
        rim.radius = fmax(rim.radius, fmax(fabs(rim.cx - a.x), fabs(rim.cy - a.y)));
        longest2 = fmax(longest2, (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y));
    }
    double black = fit->lv.black, white = fit->lv.white;
    if (!(rim.radius > 4 && rim.radius < 128 && white - black >= 20)) return 0;
    /* If even the narrow dimension spans a full profile per cell, the ordinary
     * side estimator resolves the rim directly. Interior cell rounding on a
     * large raster print can otherwise pull the extrapolated corner off it. */
    double area = signed_area(seed), span = 2 * CLIP_REACH * CLIP_GRID;
    if (area * area > span * span * longest2) return 0;
    square_to_quad(seed, rim.H);
    int light[64] = {0};
    uint64_t code = family->codes[fit->early.id];
    for (int k = 0; k < family->nbits; k++) light[family->cell[k]] = (int)(code >> (family->nbits - 1 - k) & 1);
    /* A narrow blurred border contaminates a level taken half a cell away.
     * Include the quiet margin and the adjoining dark cells when visible. */
    for (int axis = 0; axis < 2; axis++) for (int end = 0; end < 2; end++) for (int t = 0; t < 8; t++) {
        double along = (t + .5) / 8, inward = end ? -1 : 1;
        vec2 border = rim_position(&rim, axis, end + inward / 16, along);
        vec2 quiet = rim_position(&rim, axis, end - inward / 16, along);
        vec2 outer = rim_position(&rim, axis, end - 3 * inward / 16, along);
        if (inside_frame(view, border)) black = fmin(black, sample_bilinear(view, border.x, border.y));
        if (inside_frame(view, quiet)) white = fmax(white, sample_bilinear(view, quiet.x, quiet.y));
        if (inside_frame(view, outer)) white = fmax(white, sample_bilinear(view, outer.x, outer.y));
        int inner = end ? 6 : 1;
        if (!light[axis ? 8 * inner + t : 8 * t + inner]) {
            vec2 ink = rim_position(&rim, axis, end + inward / 8, along);
            if (inside_frame(view, ink)) black = fmin(black, sample_bilinear(view, ink.x, ink.y));
        }
    }
    rim.contrast = white - black;
    rim.midpoint = .5 * (black + white);
    if (view->invert) rim.midpoint = 255 - rim.midpoint;
    /* Reserve a native measurement of every visible side before interior
     * transitions consume the bounded sample buffer. */
    for (int axis = 0; axis < 2; axis++) {
        collect_rim_segment(&rim, axis, 0, 0, 1, 1);
        collect_rim_segment(&rim, axis, 1, 0, 1, 0);
    }
    collect_ink_edges(&rim, light, 0);
    collect_ink_edges(&rim, light, 1);
    return fit_rim_crossings(&rim, seed, measured);
}

/* Distances use pixel centres (0 .. size - 1). A fitted side on the
 * physical frame boundary is half a pixel beyond the last centre. */
static double rim_overhang(const image_view *im, double x, double y) {
    return fmax(0, fmax(fmax(-x, x - (im->w - 1)), fmax(-y, y - (im->h - 1))));
}

typedef enum { RIM_UNSUPPORTED, RIM_CORNERS, RIM_PAYLOAD } rim_use;

/* Decide the reading geometry from the fitted rim before inspecting payload
 * intensities. A grazing extrapolation offers little leverage on an uncertain
 * word. A small adjustment also cannot reveal several off-sensor cells. */
static rim_use clipped_rim_use(const image_view *view, const family_layout *family, const candidate_fit *fit,
                               const napa_params *params, const vec2 measured[4]) {
    double depth = 0, prior_depth = 0, movement = 0;
    for (int k = 0; k < 4; k++) {
        double x = fit->early.corners[2*k], y = fit->early.corners[2*k+1];
        depth = fmax(depth, rim_overhang(view, measured[k].x, measured[k].y));
        prior_depth = fmax(prior_depth, rim_overhang(view, x, y));
        movement = fmax(movement, hypot(measured[k].x - x, measured[k].y - y));
    }
    /* Extrapolating an exact seed another full cell beyond the sensor
     * changes payload phase without any new image support there. */
    if (fit->early.hamming == 0 && depth > prior_depth &&
        (depth - prior_depth) * (depth - prior_depth) * CLIP_GRID * CLIP_GRID >= fabs(signed_area(measured)))
        return RIM_UNSUPPORTED;
    if (fit->early.hamming > 1 && depth < 1 && (depth == 0 || prior_depth > .5)) return RIM_CORNERS;
    double H[9];
    square_to_quad(measured, H);
    if (fit->early.hamming > params->max_hamming && movement < 2) {
        int missing = 0;
        for (int y = 1; y < CLIP_GRID - 1; y++) for (int x = 1; x < CLIP_GRID - 1; x++) {
            vec2 p = project(H, (x + .5) / CLIP_GRID, (y + .5) / CLIP_GRID);
            if (!sample_is_observed(view, p.x, p.y) && ++missing > params->max_hamming) return RIM_CORNERS;
        }
    }
    double grid[64], border[28], black, white;
    int dark = read_border(family, view, H, params->min_contrast, grid, border, &black, &white, NULL);
    /* An outline that fails the dark-border measurement supplies neither the
     * payload grid nor the reported corners. */
    if (dark < min_border(family, params->min_border_cells)) return RIM_UNSUPPORTED;
    /* Use the rim to report a small correction to a fully visible exact
     * seed. The ordinary refinement can confirm that word on its own grid. */
    if (fit->early.hamming == 0 && depth == 0 && prior_depth == 0 && movement < 1.0) return RIM_CORNERS;
    return RIM_PAYLOAD;
}

/* Each corner shares a side with independent subpixel crossings when an
 * opposite pair traverses sensor rows or columns. For a single tilted side
 * whose closure error stays within one pixel, require the weakest rim contrast
 * to improve by a full contrast threshold per sample on a corrected word. */
static int native_compact_corners(const image_view *view, const vec2 prior[4], int corrected,
                                  int min_contrast, vec2 measured[4]) {
    /* Fewer than two native pixel areas per cell leaves the rim's phase
     * unresolved. If three corners predict the fourth within half a pixel,
     * the ordinary side fits already agree at native sampling precision. */
    const double warp_x = prior[0].x - prior[1].x + prior[2].x - prior[3].x;
    const double warp_y = prior[0].y - prior[1].y + prior[2].y - prior[3].y;
    const double warp2 = warp_x * warp_x + warp_y * warp_y;
    if (signed_area(prior) >= 2 * CLIP_GRID * CLIP_GRID || warp2 <= 0.25) return 0;
    int tilted = 0;
    for (int k = 0; k < 4; k++) {
        const vec2 a = prior[k], b = prior[(k + 1) & 3];
        if (fmin(fabs(a.x - b.x), fabs(a.y - b.y)) >= 1) tilted |= 1 << k;
    }
    const int opposing = (tilted & 5) == 5 || (tilted & 10) == 10;
    if ((!opposing && (!tilted || !corrected)) || !measured_tiny_rim(view, prior, measured, 1)) return 0;
    if (!opposing && warp2 <= 1) {
        double h[9];
        square_to_quad(prior, h);
        const double before = contour_rim_support(view, h, min_contrast);
        square_to_quad(measured, h);
        if (contour_rim_support(view, h, min_contrast) <= before + 8 * min_contrast) return 0;
    }
    /* Each reported vertex already locates the native pixels containing its
     * fitted sides. Apply at most half a pixel of subpixel correction. */
    for (int k = 0; k < 4; k++) {
        const double dx = measured[k].x - prior[k].x, dy = measured[k].y - prior[k].y;
        const double shift = vec_length(dx, dy);
        if (shift > 0.5) {
            measured[k].x = prior[k].x + 0.5 * dx / shift;
            measured[k].y = prior[k].y + 0.5 * dy / shift;
        }
    }
    return 1;
}

static refinement_result refine_decoded_candidate(napa_detector *det, const image_view *view, const decode_policy *policy,
                                    candidate_fit *fit, napa_detection *result, image_view *result_view, pass_timer *timer) {
    const int W = det->fam.width, width = view->w, height = view->h, stride = view->stride;
    const uint8_t *img = view->p;
    vec2 measured_rim[4];
    const rim_use rim = W == CLIP_GRID && det->fam.grid == CLIP_GRID && policy->params->min_tag_px < 16 &&
        !det->has_camera_gamma && policy->bit_limit < 0 && !lens_bends(view, fit->fine) &&
        measure_clipped_rim(view, &det->fam, fit, measured_rim)
        ? clipped_rim_use(view, &det->fam, fit, policy->decode_params, measured_rim) : RIM_UNSUPPORTED;
    if (rim == RIM_PAYLOAD) {
        if (!decode_quad(det, view, measured_rim, policy->decode_params, 0, result, NULL, NULL, NULL))
            return REFINE_DECODE_FAILED;
        /* A provisional orientation can be wrong. Its visible crossings may
         * still determine the rim: require an exact final word to overturn it. */
        int same = result->id == fit->early.id && result->corners[0] == measured_rim[0].x &&
                   result->corners[1] == measured_rim[0].y;
        if (!same && (result->hamming != 0 || fit->early.hamming <= policy->decode_params->max_hamming))
            return REFINE_DECODE_FAILED;
        *result_view = *view;
        return REFINE_ACCEPTED;
    }
    /* Confirm the word on the initial reading grid. Its canonical order identifies
     * which two measured ink borders meet at each reported vertex. */
    if (!det->has_camera_gamma && !fit->frame_sides &&
        fit->lv.black > 4 && fit->lv.white < 250 &&
        fabs(fit->early.corners[0] - fit->early.corners[4]) +
        fabs(fit->early.corners[1] - fit->early.corners[5]) >= NAPA_FINAL_POINTS) {
        vec2 q[4];
        for (int k = 0; k < 4; k++)
            q[k] = (vec2){fit->early.corners[2 * k], fit->early.corners[2 * k + 1]};
        vec2 reading[4];
        memcpy(reading, q, sizeof reading);
        if (raster_quad(view, q, det->fam.cells, &fit->lv) && !lens_bends(view, q) &&
            decode_quad(det, view, reading, policy->decode_params, 0, result, NULL, NULL, NULL) &&
            result->id == fit->early.id && result->hamming == 0 &&
            result->corners[0] == reading[0].x && result->corners[1] == reading[0].y) {
            for (int k = 0; k < 4; k++) {
                result->corners[2 * k] = q[k].x;
                result->corners[2 * k + 1] = q[k].y;
            }
            *result_view = *view;
            return REFINE_ACCEPTED;
        }
    }
    /* An exact undersized tag may correct one bit (small_tag_one_bit): raise its decodes' limit to one. */
    decode_policy one_bit_policy;
    napa_params one_bit;
    if (policy->bit_limit == 0 && policy->decode_params->max_hamming == 0 && small_tag_one_bit(det, policy->params, &fit->early)) {
        one_bit = *policy->decode_params, one_bit.max_hamming = 1;
        one_bit_policy = *policy, one_bit_policy.decode_params = &one_bit, one_bit_policy.bit_limit = 1;
        policy = &one_bit_policy;
    }
    image_view lin_view = *view;
    const image_view *rview = view;
    refine_attempt chosen;
    int try_linear = 0;
    /* With a camera gamma set, refine on a tone-linearized copy of the tag's own rectangle: blur is linear in light,
     * so edges there sit where the fits expect. A tag too dark to clear the contrast floor in linear terms stays raw. */
    if (det->has_camera_gamma && linear_contrast_enough(det, &fit->lv, policy->params)) {
        double cell = 0;
        for (int k = 0; k < 4; k++) {
            double ex = fit->fine[(k + 1) & 3].x - fit->fine[k].x, ey = fit->fine[(k + 1) & 3].y - fit->fine[k].y;
            cell += sqrt(ex * ex + ey * ey) / (4.0 * W);
        }
        double x0 = fit->fine[0].x, x1 = fit->fine[0].x, y0 = fit->fine[0].y, y1 = fit->fine[0].y;
        for (int k = 1; k < 4; k++) {
            if (fit->fine[k].x < x0) x0 = fit->fine[k].x;
            if (fit->fine[k].x > x1) x1 = fit->fine[k].x;
            if (fit->fine[k].y < y0) y0 = fit->fine[k].y;
            if (fit->fine[k].y > y1) y1 = fit->fine[k].y;
        }
        const double margin = NAPA_LINEAR_MARGIN_CELLS * cell + NAPA_LINEAR_MARGIN_PIXELS;
        int ix0 = (int)(x0 - margin), ix1 = (int)(x1 + margin) + 1, iy0 = (int)(y0 - margin), iy1 = (int)(y1 + margin) + 1;
        if (ix0 < 0) ix0 = 0;
        if (iy0 < 0) iy0 = 0;
        if (ix1 > width - 1) ix1 = width - 1;
        if (iy1 > height - 1) iy1 = height - 1;
        if (det->linear_capacity < (size_t)width * height) {
            free(det->linear_frame);
            det->linear_frame = (uint8_t *)calloc((size_t)width * height, 1);
            det->linear_capacity = det->linear_frame != NULL ? (size_t)width * height : 0;
            if (det->linear_frame == NULL) return REFINE_NO_MEMORY;
        }
        if (ix1 > ix0 && iy1 > iy0) {
            for (int y = iy0; y <= iy1; y++) {
                const uint8_t *src = img + (size_t)y * stride;
                uint8_t *dst = det->linear_frame + (size_t)y * width;
                for (int x = ix0; x <= ix1; x++) dst[x] = det->linearize[src[x]];
            }
            lin_view.p = det->linear_frame, lin_view.stride = width;
            try_linear = 1;
        }
    }
    if (try_linear) {
        refine_attempt lin_att;
        refine_view_attempt(det, &lin_view, policy, fit, &lin_att, timer);
        /* Accept linearized directly unless it failed or (for undersized tags) needed a 1-bit correction, in which
         * case also check whether the raw frame decodes exact (0 bits) before keeping the linearized 1-bit decode. */
        if (lin_att.status == REFINE_ACCEPTED && !(policy->bit_limit == 1 && lin_att.q.d.hamming > 0)) {
            chosen = lin_att;
            rview = &lin_view;
        } else {
            refine_attempt raw_att;
            refine_view_attempt(det, view, policy, fit, &raw_att, timer);
            if (raw_att.status == REFINE_ACCEPTED &&
                (lin_att.status != REFINE_ACCEPTED || raw_att.q.d.hamming == 0)) {
                chosen = raw_att;
                rview = view;
            } else if (lin_att.status == REFINE_ACCEPTED) {
                chosen = lin_att;
                rview = &lin_view;
            } else {
                return raw_att.status;
            }
        }
    } else {
        refine_view_attempt(det, view, policy, fit, &chosen, timer);
        if (chosen.status != REFINE_ACCEPTED) return chosen.status;
        rview = view;
    }
    refined_quad q = chosen.q;
    *fit = chosen.fit;
    const vec2 second = chosen.second;
    const uint64_t code = chosen.code;
    /* Once an undersized tag decodes exact (0 corrected bits), tighten its policy back to exact so downstream
     * repairs cannot drift to a 1-bit match (including on an ID that differed from the first fit). */
    if (policy->bit_limit == 1 && q.d.hamming == 0) {
        one_bit.max_hamming = 0;
        one_bit_policy.bit_limit = 0;
    }
    /* A side on the frame edge stands in for a cut-off one: measure where its corners really are. Decoding
     * may have reversed the winding (swapped corners 1 and 3), which reverses the side order. */
    q.cut = fit->frame_sides;
    if (q.cut && (q.finer[1].x != second.x || q.finer[1].y != second.y))
        q.cut = (q.cut & 1) << 3 | (q.cut & 2) << 1 | (q.cut & 4) >> 1 | (q.cut & 8) >> 3;
    if (q.cut) {
        vec2 extended[4];
        napa_detection d1;
        if (!extend_cut_sides(&det->fam, rview, q.finer, q.cut, code, q.final_lv.black, q.final_lv.white, extended) ||
            !decode_quad(det, rview, extended, policy->decode_params, 0, &d1, NULL, NULL, NULL) ||
            !within_bit_limit(policy, d1.hamming) || d1.id != q.d.id) {
            return REFINE_CUT_FAILED; /* cut extension failed without changing the component fate */
        }
        q.d = d1;
        memcpy(q.finer, extended, sizeof q.finer);
    }
    border_correction correction;
    correct_border_geometry(det, rview, policy, &q, &correction);
    select_curve_geometry(det, rview, policy, &q, &correction);
    if (polish_decoded_corners(det, rview, policy, &q, &correction) < 0) return REFINE_NO_MEMORY;
    if (chosen.provisional &&
        (q.d.hamming > policy->decode_params->max_hamming || q.d.id != fit->early.id))
        return REFINE_DECODE_FAILED;
    *result_view = *rview;
    *result = q.d;
    if (!q.cut && (policy->params->min_tag_px < 16 || q.cell < NAPA_SMALL_CELL_PX) && W == 8 && det->fam.grid == 8) {
        vec2 prior[4], sample[4], measured[4];
        for (int k = 0; k < 4; k++) prior[k] = (vec2){result->corners[2*k], result->corners[2*k+1]};
        int oblique = 0;
        int outside = 0;
        for (int k = 0; k < 4; k++) outside += !sample_is_observed(rview, prior[k].x, prior[k].y);
        /* When the border is narrower than two pixels, an axis-aligned rim's
         * outer pixel row still gives uniform coverage. In small-tag mode use
         * it when the ordinary fit fails half-pixel parallelogram closure. */
        const double warp_x = prior[0].x - prior[1].x + prior[2].x - prior[3].x;
        const double warp_y = prior[0].y - prior[1].y + prior[2].y - prior[3].y;
        /* Rim measurements assume linear light: with a camera gamma that is
         * the linearized view only. */
        const int linear_light = !det->has_camera_gamma || rview == &lin_view;
        const int bent = policy->params->min_tag_px < 16 && lens_bends(rview, prior);
        const int raster_eligible = policy->params->min_tag_px >= 16 ||
            (!bent && linear_light && warp_x * warp_x + warp_y * warp_y > 0.25);
        int raster = raster_eligible && q.cell < NAPA_SMALL_CELL_PX && !outside &&
                     compact_raster_quad(rview, prior, measured, q.final_lv.black, q.final_lv.white);
        const int compact = policy->params->min_tag_px < 16 && tiny_sampling_quad(prior, sample, &oblique, 0, 0);
        /* Wider cells already have resolved crossings on the linearized
         * image. A clipped corner alone does not call for the compact fit. */
        const int clipped_compact = outside == 1 && (rview != &lin_view || compact);
        const int native = !raster && compact && !oblique && !outside && !bent && linear_light &&
            native_compact_corners(rview, prior, q.d.hamming > 0, policy->params->min_contrast, measured);
        if (raster || native || (policy->params->min_tag_px < 16 && ((compact && oblique) || clipped_compact) &&
            measured_tiny_rim(rview, prior, measured, 1))) {
            for (int k = 0; k < 4; k++) {
                result->corners[2*k] = measured[k].x;
                result->corners[2*k+1] = measured[k].y;
            }
        }
    }
    /* The ordinary read can confirm the preliminary ID on its own geometry.
     * Report the crossing fit in the orientation of the confirmed word. */
    if (rim == RIM_CORNERS && result->id == fit->early.id) {
        int first = 0;
        double nearest = HUGE_VAL;
        for (int k = 0; k < 4; k++) {
            double d = hypot(result->corners[0] - measured_rim[k].x, result->corners[1] - measured_rim[k].y);
            if (d < nearest) nearest = d, first = k;
        }
        for (int k = 0; k < 4; k++) {
            vec2 p = measured_rim[(first + k) & 3];
            result->corners[2*k] = p.x;
            result->corners[2*k+1] = p.y;
        }
    }
    return REFINE_ACCEPTED;
}

typedef struct pass_config {
    image_view view;
    const napa_params *params;
    const uint8_t *pimg;
    int pw, ph, pstride, base, lo, hi, split, watch, shadow, shaped;
    double sx, sy, offx, offy, smax;
    first_fit_memo *fits; /* NULL unless detect_ordinary records or replays initial fits */
} pass_config;

/* Counts and restart state persist while each level's scratch is reused. */
typedef struct {
    napa_detection *out;
    int max_out, found, piece_found, shape_found;
    size_t fine_whole_count, fate_off, fates_kept;
    int necks, redone, touching;
} pass_outputs;

typedef struct {
    const uint8_t *gray;
    int prev_lw, floor_stride, contrast;
    int boxed; /* some level so far was replaced by box averages, so every later one samples them */
    int prev_s; /* the previous level's stride */
} level_sampling;

typedef struct {
    int boxed_outlines;
    int s, lw, lh, last, redo;
    int nruns, ncand, npieces, fine, covered_prefix;
    int contours_deferred;
    int extremes_deferred; /* threads: the candidates' extremes are left to the pre-pass (memo_candidates) */
} candidate_level;

static int sample_threshold_level(napa_detector *det, const pass_config *config, const pass_outputs *outputs,
                                  level_sampling *sampling, candidate_level *level, pass_timer *timer, uint8_t *coarse) {
    image_view view = config->view;
    const napa_params *params = config->params;
    const uint8_t *pimg = config->pimg;
    int pw = config->pw;
    int ph = config->ph;
    int pstride = config->pstride;
    int base = config->base;
    int split = config->split;
    int shadow = config->shadow;
    int lazy_rows = 0, streamed = 0;
    gather_job rake = {det, pimg, pw, pstride, level->lw, level->lh, level->s, view.invert};
    det->rake_deferred = 0;

    size_t pixels = (size_t)level->lw * level->lh;
    size_t tiles = (size_t)((level->lw + TILE - 1) / TILE) * ((level->lh + TILE - 1) / TILE);
    if (ensure_buffers(det, pixels, tiles, (size_t)level->lw, pixels / 2 + (size_t)level->lh + 1) != 0) return -2;

    PROF_START;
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
        for (int y = 0; y < level->lh; y++) {
            const int step = level->s / sampling->prev_s; /* always 2 */
            const uint8_t *src = sampling->gray + (size_t)(step * y) * sampling->prev_lw;
            if (sampling->gray == det->level && step == 2) gather2(coarse + (size_t)y * level->lw, src, level->lw);
            /* Unlike owned scratch, an odd borrowed final row has no spare byte. */
            else gather_row(coarse + (size_t)y * level->lw, src, level->lw, step, det->ssse3);
        }
        sampling->gray = coarse;
    }
    sampling->prev_lw = level->lw, sampling->prev_s = level->s;
    PROF_MARK(PROF_RAKE);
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
#if defined(NAPA_LINUX_AARCH64) && defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
            if (level->s == 2 && base != 1) {
                box_rake2_job job = {det->level, pimg, level->lw, level->lh, pw, ph, pstride};
                pool_run(pool_for(det, pixels), box_rake2_part, &job, (level->lh + BOX_RAKE_ROWS - 1) / BOX_RAKE_ROWS);
            } else
#endif
            {
                if ((size_t)pw > det->box_capacity) {
                    uint16_t *p = (uint16_t *)realloc(det->box_rows, sizeof(uint16_t) * 2 * (size_t)pw);
                    if (p == NULL) return -2;
                    det->box_rows = p;
                    det->box_capacity = (size_t)pw;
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
    det->level_contrast_min = !shadow && (level->s == base || (base > 1 && level->s == 2 * base)) && !level->last
        ? (uint8_t)(params->min_contrast * NAPA_FINEST_CONTRAST_NUM / NAPA_FINEST_CONTRAST_DEN > 255
                        ? 255 : params->min_contrast * NAPA_FINEST_CONTRAST_NUM / NAPA_FINEST_CONTRAST_DEN)
        : 0;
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
        pw == view.w && ph == view.h && !config->offx && !config->offy && det->fam.width == 8 && det->fam.grid == 8 && det->fam.cells == 8) {
        det->contour_bit_stride = split ? 0 : (level->lw + 63) / 64 + 1;
        /* Split labelling stores inline runs and leaves the paired-row bitmap
         * idle. Its bytes hold the split contours' half-tile thresholds. */
        if (split) {
            size_t caps = (size_t)((level->lh + 1) / 2) * (level->lw / 2 + 67);
            if (reserve_level_bits(det, (caps + 7) / 8) != 0) return -2;
        }
        if (tiles > det->contour_capacity) {
            uint8_t *p = (uint8_t *)realloc(det->contour_tiles, tiles);
            if (!p) return -2;
            det->contour_tiles = p;
            det->contour_capacity = tiles;
        }
        det->contour_width = (level->lw + 3) / 4;
    }

    det->level_view = sampling->gray == det->level ? NULL : sampling->gray;
    /* Keyed by sampling step: the passes can start from different steps. On one frame, with one contrast setting, a
     * step holds the same samples in two passes that started from the same step (every boxing decision repeats), or
     * in two that never box-averaged (both took every s-th pixel). Otherwise one may hold averages the other doesn't. */
    saved_extrema *saved = level->s < 32 ? &det->saved[level->s] : NULL;
    const int reuse = saved != NULL && saved->valid && (saved->base == base || (!saved->boxed && !sampling->boxed)) &&
        ((shadow && det->extrema_ready) || (!shadow && level->redo && det->extrema_wanted));
    det->level_extrema_in = reuse ? saved->tiles : NULL;
    det->level_extrema_out = NULL;
    if (det->extrema_wanted && !reuse && saved != NULL) {
        if (2 * tiles > saved->capacity) {
            uint8_t *p = (uint8_t *)realloc(saved->tiles, 2 * tiles);
            if (p == NULL) return -2;
            saved->tiles = p;
            saved->capacity = 2 * tiles;
        }
        saved->base = base, saved->boxed = sampling->boxed, saved->valid = 0;
        det->level_extrema_out = saved->tiles;
    }
    image_view boxed_source = {pimg, pw, ph, pstride, 0, NULL};
    det->boxed_source = sampling->boxed && det->level_half && sampling->contrast > det->rescue_floor ? &boxed_source : NULL;
    /* Where at least one region has an ordinary floor, retain the existing boxed calm-tile test. */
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
    if (level->nruns < 0) return -2;
    PROF_MARK(PROF_THRESHOLD);
    return 0;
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
                                     candidate_level *level, pass_timer *timer);

/* Whether a detection so far covers the centre of a candidate's box on a level of stride s (levels run fine to coarse,
 * so a coarser blob there is the same tag). Assembly and keep_uncovered must drop the same candidates. */
static int box_covered(const napa_detector *det, const pass_config *config, const pass_outputs *outputs, int s,
                       int minx, int maxx, int miny, int maxy) {
    const int found = outputs->found < outputs->max_out ? outputs->found : outputs->max_out;
    const double sx = config->sx, sy = config->sy;
    const int bw = maxx - minx + 1, bh = maxy - miny + 1;
    return covered_footprint(outputs->out, det->out_centers, found, 0.5 * (minx + maxx) * s * sx + config->offx,
                             0.5 * (miny + maxy) * s * sy + config->offy,
                             0.3 * s * (bw * sx > bh * sy ? bw * sx : bh * sy) + 2.0);
}

/* A pre-pass job over the level's first n candidates (det->cands), with the pass's geometry and settings. It only works
 * out rough quads, screens and first fits; callers turn on the rest. */
static memo_job memo_job_for(napa_detector *det, const pass_config *config, const candidate_level *level, int n) {
    memo_job j = {0};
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
    pass_timer timing = {0};
    job->status = sample_threshold_level(job->det, job->config, job->outputs, job->sampling, job->level, &timing, job->pixels);
    if (job->status == 0 && job->early) {
        /* The outputs are this level's starting ones until its loop: assembly drops what they cover now, and
         * keep_uncovered what this level's loop adds. */
        napa_detector *det = job->det;
        const pass_config *config = job->config;
        candidate_level *level = job->level;
        job->status = assemble_level_candidates(det, config, job->outputs, level, &timing);
        job->assembled = job->status == 0;
        const int ncand = level->ncand;
        if (job->assembled && ncand > 0 && memo_reserve(det, ncand)) {
            order_largest_first(det, ncand); /* as process_level_candidates orders them */
            memo_job *c = &job->coarse;
            *c = memo_job_for(det, config, level, ncand);
            c->order = det->memo_order, c->fit_only = 1, c->ordinary_jobs = ncand;
            if (level->extremes_deferred) c->runs = det->runs;
            c->bits = det->level_bits, c->bit_stride = (level->lw + 63) / 64 + 1;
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
    double best_area = m->area, perim_q = m->perimeter;
    vec2 rough[4];
    rough_corners(m->pick, j->s, j->sx, j->sy, j->offx, j->offy, rough);
    decode_ahead(j, thread_detector(det, worker), m, comp, bw, bh, best_area, perim_q, rough);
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
    level->covered_prefix = outputs->found < outputs->max_out ? outputs->found : outputs->max_out;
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
        kj.job = memo_job_for(det, config, level, n);
        kj.job.ahead = 1;
        kj.list = list;
        prepare_workers(det);
        pool_run(det->pool, decode_kept, &kj, nk);
    }
}

/* Whether a level's ordinary candidates get the threaded pre-pass (memo_candidates). (A camera's lens memo isn't
 * shared safely.) */
static int level_pre_pass_possible(const napa_detector *det, const image_view *view, const candidate_level *level) {
    (void)view;
    return det->pool != NULL && !level->redo;
}
static int level_pre_pass(const napa_detector *det, const image_view *view, const candidate_level *level) {
    return level_pre_pass_possible(det, view, level) && level->ncand >= 2 * MEMO_CHUNK;
}

/* One forward link per run. Each retained tail links to itself. */
static int reserve_run_lists(napa_detector *det, int nruns) {
    if ((size_t)nruns > det->cand_runs_capacity) {
        int32_t *p = (int32_t *)realloc(det->cand_runs, (size_t)nruns * sizeof(int32_t));
        if (p == NULL) return 0;
        det->cand_runs = p, det->cand_runs_capacity = (size_t)nruns;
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
                                     candidate_level *level, pass_timer *timer) {
    level->contours_deferred = level->extremes_deferred = 0;
    int base = config->base;
    int lo = config->lo;
    int hi = config->hi;
    int split = config->split;
    int shadow = config->shadow;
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
     * Candidate selection consumes each head before replacing its slot with the candidate index. */
    /* A short level can add the extrema as it scans, without building and following run lists. */
    const int listed = paired && level->nruns >= 256 && level_pre_pass_possible(det, &config->view, level) &&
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
#elif defined(NAPA_NO_SIMD) && (defined(__x86_64__) || defined(_M_X64))
        for (int i = 0; i < level->nruns; i++) {
            const int32_t pi = P[i];
            const uint16_t x0 = R[i].x0, x1 = R[i].x1, y = R[i].y, rows = R[i].rows;
            const uint16_t maxy = (uint16_t)(y + (rows >> 1));
            int32_t r;
            if (pi == i) {
                r = nroots++;
                B[r].count = 0;
                B[r].minx = x0, B[r].maxx = x1;
                B[r].miny = (uint16_t)(y + !(rows & 1)), B[r].maxy = maxy;
            } else {
                r = -P[pi] - 1;
                B[r].minx = x0 < B[r].minx ? x0 : B[r].minx;
                B[r].maxx = x1 > B[r].maxx ? x1 : B[r].maxx;
                B[r].maxy = maxy > B[r].maxy ? maxy : B[r].maxy;
            }
            P[i] = -r - 1;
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
     * narrow side is still min_tag_px or more, and decoding rejects thin blobs that aren't tags. */
    /* Only the finest grid tries smaller wholes; coarser bands already overlap the
     * established finer candidates. Defer these additions and hold them to stricter decodes
     * (an exact payload, or one bit under small_tag_one_bit). */
    int min_size = base > 1 && s == base ? (5 * W + 4) / 8 : lo;
    /* Overlapping size bands retain tilted tags. Large fine-grid outlines wait until
     * established proposals finish, because they can merge into their background later. */
    int max_size = level->last ? 1 << 30 : hi;
    level->ncand = 0;
    /* Unsplit candidate boxes are checked against this stable prefix before extrema. */
    level->covered_prefix = !split ? (outputs->found < outputs->max_out ? outputs->found : outputs->max_out) : 0;
    const int check_solid = paired && nroots > level->lw && det->fam.fill_limit < 1.0;
    for (int i = 0; i < nroots; i++) {
        int first_run = listed ? det->slot[i] : 0;
        det->slot[i] = -1;
        if (B[i].count < 0) continue; /* a piece joined into an earlier one */
        int t_minx = B[i].minx, t_maxx = B[i].maxx, t_miny = B[i].miny, t_maxy = B[i].maxy;
        int bw = t_maxx - t_minx + 1, bh = t_maxy - t_miny + 1;
        int big = bw > bh ? bw : bh, small = bw < bh ? bw : bh;
        /* Larger fine-grid wholes are retained below; split pieces keep their size cap. */
        /* At native resolution the short dimension can still carry one sample
         * per cell when the long side is well outside this scale band. */
        int slender = config->params->min_tag_px < 16 && W == 8 && s == 1 && !shadow &&
                      small >= W - 2 && big >= 2 * small;
        int outside_band = slender ? (big > max_size && small > hi) || big > 16 * small
                                   : !ordinary_box_in_band(small, big, min_size, max_size);
        if (outside_band) {
            if (big >= 4) TRACE(small < min_size ? 1 : big > max_size ? 2 : 3);
            continue;
        }
        if (check_solid && solid_word_box(det->level_bits, (level->lw + 63) / 64 + 1,
                                          t_minx, t_miny, bw, bh)) continue;
        /* Without split-piece dependencies, a candidate covered by an earlier level
         * will still be covered when decoded outputs grow later in this level. */
        if ((shadow || !split) && box_covered(det, config, outputs, s, t_minx, t_maxx, t_miny, t_maxy)) continue;
        if ((size_t)level->ncand >= det->cand_capacity) {
            size_t cap = det->cand_capacity ? 2 * det->cand_capacity : 256;
            component *c = (component *)realloc(det->cands, cap * sizeof(component));
            if (c == NULL) return -2;
            det->cands = c;
            det->cand_capacity = cap;
        }
        component *c = &det->cands[level->ncand];
        c->boxed_outline = level->boxed_outlines;
        c->count = 0;
        c->has_extrema = 0;
        c->work.rows.aspect = 0;
        if (config->params->min_tag_px < 16 && W == 8 && !shadow && big >= NAPA_SLENDER_ASPECT * small) {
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
    if (!level->ncand && !level->npieces) {
        PROF_MARK(PROF_BLOBS);
        return 0;
    }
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
    level->extremes_deferred = listed && level->npieces == 0 && level_pre_pass(det, &config->view, level) &&
        memo_reserve(det, level->ncand);
    if (paired && !level->extremes_deferred) {
        const uint64_t *bits = det->level_bits;
        const int stride = (level->lw + 63) / 64 + 1;
        /* The candidates' runs, gathered without a branch per run into the blob boxes' storage (no longer read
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
            if (det->pieces[k].work.rows.y >= 0) comp_flush_row(&det->pieces[k]); /* not: pieces given no runs */
    }
    if (!paired) for (int ci = 0; ci < level->ncand; ci++) comp_flush_row(&det->cands[ci]);
    level->contours_deferred = det->contour_width && level->extremes_deferred && !config->view.lens;
    if (det->contour_width && !level->contours_deferred) {
        contour_job job = { det, &config->view, level->ncand, config->params->min_contrast,
                            (level->lw + 63) / 64 + 1, level->extremes_deferred, contour_level_for(det) };
        /* The lens fit shares a memo. Keep its existing raster evaluation order. */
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
    PROF_MARK(PROF_BLOBS);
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

static int decode_initial_candidate(napa_detector *det, const image_view *view, const decode_policy *policy,
                                    candidate_fit *fit, const vec2 rough[4], double regrow_extent) {
    const napa_params *params = policy->params, *decode_params = policy->decode_params;
    const int W = det->fam.width;
    const double cells = det->fam.cells;
    vec2 finer[4];
    vec2 probe[4];
    fit->lv.weak_small_border = 0; fit->lv.black = 255; fit->lv.white = 0; fit->lv.has_model = 0; fit->lv.model_pending = 0;
    memcpy(probe, fit->fine, sizeof probe);
    const int ordinary = decode_params->max_hamming > det->fam.soft_hamming
        ? decode_params->max_hamming : det->fam.soft_hamming;
    const int internal = ordinary < det->fam.recommended_hamming &&
        (policy->bit_limit >= 0 || params->max_hamming >= det->fam.recommended_hamming);
    const int lookahead = !internal && !policy->piece && !policy->shadow && policy->bit_limit < 0 &&
        ordinary < det->fam.recommended_hamming && fabs(signed_area(probe)) >= 4.0 * W * W &&
        (params->min_tag_px >= 16 || (!det->has_camera_gamma && !lens_bends(view, probe)));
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
    /* The blob can include the white quiet zone when that margin is darker than the
     * background around it (a grey card on a bright wall): then this quad is the margin's
     * outline and the black square is its inner 8/10. Refit there and try once more. */
    int rescue_sides = 0;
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
         * more light border cells): this skips 86% of retries and kept every rescue tested. */
        double Hin[9], igrid[256], iborder[64], iring[4 * 16 + 4], iblk = 0, iwht = 0;
        square_to_quad(inner, Hin);
        const int dark = read_border(&det->fam, view, Hin, params->min_contrast / 2, igrid, iborder, &iblk, &iwht, iring);
        if (dark >= 0 && dark >= min_border(&det->fam, params->min_border_cells) - 6 && W > 2) {
            /* Sides of fit->fine already on the black border put inner's outer ring onto that dark border
             * and inner's border into the brighter payload. Leave those sides unstepped using the samples
             * already read above, so one fit_sides pass lands on all four border edges. */
            const int o_ = det->fam.outer, G_ = det->fam.grid;
            double rside[4] = {0, 0, 0, 0}, bside[4] = {0, 0, 0, 0};
            for (int k = 1; k <= W; k++) {
                rside[0] += iring[2 * k];
                rside[2] += iring[2 * k + 1];
                rside[3] += iring[2 * (W + 2) + 2 * (k - 1)];
                rside[1] += iring[2 * (W + 2) + 2 * (k - 1) + 1];
            }
            for (int k = 1; k < W - 1; k++) {
                bside[0] += igrid[o_ * G_ + k + o_];
                bside[1] += igrid[(k + o_) * G_ + W - 1 + o_];
                bside[2] += igrid[(W - 1 + o_) * G_ + k + o_];
                bside[3] += igrid[(k + o_) * G_ + o_];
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
            if (fit_sides(view, inner, finer, r_out, r, params->min_contrast, 0, 8, &fit->edge_w, NULL, cells, &rescue_sides)) {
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
                             const vec2 rough[4], double regrow_extent, candidate_outcome *out, pass_timer *timer) {
    out->view = *view;
    out->decoded = decode_initial_candidate(det, view, policy, fit, rough, regrow_extent);
    if (out->decoded < 0) return -2;
    PROF_MARK(PROF_DECODE1);
    if (!out->decoded) return 0;
    /* These four borders and all payload transitions were located on the
     * native lattice. The word and corners already passed final validation. */
    if (fit->lv.final_raster) {
        out->refined = REFINE_ACCEPTED;
        out->confirmed_one_bit = small_tag_one_bit(det, policy->params, &fit->early);
        out->d = fit->early;
        return 0;
    }
    out->refined = refine_decoded_candidate(det, view, policy, fit, &out->d, &out->view, timer);
    /* A preliminary read past the ordinary limit plus slack was admitted provisionally: only the same ID confirmed
     * within the requested limit escapes. An ordinary rough read may still resolve to another ID after refinement. */
    const int ordinary = policy->decode_params->max_hamming > det->fam.soft_hamming
        ? policy->decode_params->max_hamming : det->fam.soft_hamming;
    if (out->refined == REFINE_ACCEPTED && policy->bit_limit < 0 && !policy->piece && !policy->shadow &&
        fit->early.hamming > ordinary + 2 && !fit->lv.all_border_dark &&
        policy->params->min_tag_px >= 16 && policy->decode_params->max_hamming < det->fam.recommended_hamming &&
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
    /* Ordinary rough corners are dark samples. A completed small corner is a
     * geometric hypothesis from the same component bounds, not a new dark sample.
     * Retain the established mostly-outward fit window and final payload validation. */
    /* Sparse paired border samples reject noise before the expensive edge profiles.
     * Permit one weak side and leave terminal proposals unscreened: their ring can have
     * local clutter that a later level would normally resolve. Final decode is unchanged. */
    const int screen_mode = rough_screen_mode(s, last, shadow, piece, undersized_whole, params->min_border_cells);
    if (screen_mode != QUIET_ZONE_SKIP) {
        /* A tag's quiet zone is brighter than its border all the way round; the interior
         * fragments and clutter that dominate proposals average near zero. */
        const int pass = mm && mm->screen >= 0 ? mm->screen
            : quiet_zone_passes(&view, rough, 0.5 * s * smax, cells, params->min_contrast,
                                screen_mode == QUIET_ZONE_STRICT, shadow);
        if (!pass) return 0;
    }
    fit.reach = 0.5 * ((1.5 * s * smax + 1.0) + (0.5 * s * smax + 1.0));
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
            params->min_contrast, &fit.edge_w, cells, &fit.frame_sides, params->min_tag_px < 16 && cells == 8,
            base >= 3 && cells == 8 && !piece && !shadow);
    }
    if (!first_fit && !piece && !shadow && !extended_shape) {
        int supported_pick[4][2];
        memcpy(supported_pick, pick, sizeof supported_pick);
        double supported_area, supported_perimeter;
        if (restore_rough_corner(comp, supported_pick, s * sx, s * sy,
                                 1.5 * s * smax + 1.0, 4.0 * fit.reach + 2.0) &&
            !rough_quad_too_full(&det->fam, comp, supported_pick, &supported_area, &supported_perimeter) &&
            supported_area >= 0.3 * bw * bh) {
            vec2 supported[4];
            rough_corners(supported_pick, s, sx, sy, offx, offy, supported);
            if (quiet_zone_passes(&view, supported, 0.5 * s * smax, cells, params->min_contrast, 1, 0)) {
                fit.edge_w = 0, fit.frame_sides = 0;
                first_fit = fit_initial_memo(config->fits, &view, supported, fit.fine, s, smax,
                    params->min_contrast, &fit.edge_w, cells, &fit.frame_sides, params->min_tag_px < 16 && cells == 8,
                    base >= 3 && cells == 8);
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
static void decode_whole_ahead(const memo_job *j, napa_detector *wd, int index) {
    const fine_whole *whole = &j->det->fine_wholes[index];
    decode_shape_ahead(j, wd, &whole->shape, whole->stride, whole->terminal, &j->det->dmemo[index]);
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
    rough_pick(comp, undersized_whole, pick);
    double best_area, perim_q;
    if (rough_quad_too_full(&wd->fam, comp, pick, &best_area, &perim_q)) return;
    const int extended_shape = whole_is_extended(base, s, last, undersized_whole, comp, bw, bh, best_area);
    if (extended_shape && extended_shape_rejected(comp, pick, best_area, perim_q, config->params->min_tag_px < 16 && wd->fam.width == 8)) return;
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
    pass_timer timing = {0};
    const double regrow_extent = regrow_extent_for(regrown, shadow, 0, base, config->shaped, s, big_px);
    dm->ahead = decode_lens_ahead(j->det, wd, j->view, &policy, &fit, dm->rough, regrow_extent,
                                  &dm->outcome, &timing, &wd->lens_wholes, &dm->replay) == 0;
}

enum { PIECE_MIN = 48 };

enum { PIECE_COVERED = -3, PIECE_BAD_OUTLINE = -2 };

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
        if (covered_footprint(det->piece_out, det->piece_centers, job->piece_found, px, py, 0.3 * big + 2.0)) {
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

static int process_level_candidates(napa_detector *det, const pass_config *config, pass_outputs *outputs,
                                    const candidate_level *level, pass_timer *timer, next_level_job *next,
                                    int memo_ready) {
    image_view view = config->view;
    const napa_params *params = config->params;
    int base = config->base;
    int lo = config->lo;
    int split = config->split;
    int watch = config->watch;
    int shadow = config->shadow;
    int shaped = config->shaped;
    double sx = config->sx;
    double sy = config->sy;
    double offx = config->offx;
    double offy = config->offy;
    const double cells = det->fam.cells;
    const int level_stride = level->s;
    const int terminal_level = level->last;
    const int redo = level->redo;
    const int ncand = level->ncand;
    const int npieces = level->npieces;
    const int fine = level->fine;
    const int covered_prefix = level->covered_prefix;
    const int ordinary_count = ncand + npieces;
    /* With threads, work out every candidate's rough quad, screen and first fit in parallel first, and where it can,
     * its decode and refinement too; the loop below takes them in order as it would have computed them. (A camera's
     * lens memo isn't shared safely.) */
    int memo_level = 0;
    det->dmemo_n = terminal_level ? det->dmemo_ready : 0;
    /* A level with a next level to label alongside, or the terminal level with deferred wholes to work out ahead, runs
     * the pre-pass for any candidates at all. */
    const size_t pending = terminal_level ? outputs->fine_whole_count : 0;
    if (memo_ready) {
        memo_level = 1; /* the previous level's pool worked it out (sample_next_level) */
    } else if (level->extremes_deferred || level_pre_pass(det, &view, level) ||
        (det->pool != NULL && !redo && ((next != NULL && ncand >= 1) || pending > 0))) {
        if (memo_reserve(det, ncand)) { /* always, when the extremes were deferred: assemble_level_candidates reserved it */
            int ahead = can_decode_ahead(det);
            if (ahead && view.lens) reset_lens_replays(det, 0);
            if (ahead && pending > 0 && pending <= (size_t)INT32_MAX / 2) {
                if (pending > det->dmemo_capacity) {
                    delayed_memo *p = (delayed_memo *)realloc(det->dmemo, pending * sizeof(delayed_memo));
                    if (p != NULL) det->dmemo = p, det->dmemo_capacity = pending;
                }
                if (pending <= det->dmemo_capacity) det->dmemo_n = (int)pending;
            }
            /* A level of an ordinary pass with a next level works out the wholes it sets aside in its own pre-pass,
             * when every earlier level's were. */
            int wholes_now = 0, wholes_all = 0; /* wholes_all: none are left for the terminal level's pre-pass */
            const int ready = det->dmemo_ready;
            if (ahead && next != NULL && outputs->fine_whole_count == (size_t)ready && ready <= INT32_MAX - ncand) {
                if ((size_t)ncand > det->whole_index_capacity) {
                    int32_t *p = (int32_t *)realloc(det->whole_index, (size_t)ncand * sizeof(int32_t));
                    if (p != NULL) det->whole_index = p, det->whole_index_capacity = (size_t)ncand;
                }
                int count = 0;
                if ((size_t)ncand <= det->whole_index_capacity) {
                    for (int ci = 0; ci < ncand; ci++) {
                        const component *c = &det->cands[ci];
                        const int bw = c->maxx - c->minx + 1, bh = c->maxy - c->miny + 1;
                        det->whole_index[ci] = whole_set_aside(base, lo, level_stride, terminal_level, bw, bh) ? ready + count++ : -1;
                    }
                    const size_t total = (size_t)ready + (size_t)count;
                    if (total > det->dmemo_capacity && total <= (size_t)INT32_MAX / 2) {
                        delayed_memo *p = (delayed_memo *)realloc(det->dmemo, total * sizeof(delayed_memo));
                        if (p != NULL) det->dmemo = p, det->dmemo_capacity = total;
                    }
                    wholes_now = count > 0 && total <= det->dmemo_capacity;
                    wholes_all = count == 0 || wholes_now;
                }
                if (wholes_now) det->dmemo_ready = ready + count;
            }
            memo_job job = memo_job_for(det, config, level, ncand);
            job.known_out = outputs->out, job.known_centers = det->out_centers;
            job.known_count = outputs->found < outputs->max_out ? outputs->found : outputs->max_out;
            job.coverage_start = level->covered_prefix;
            if (ahead) {
                prepare_workers(det);
                /* Largest boxes first: the few candidates that go on to refine are among them, and a refinement
                 * started last would finish last. Which thread takes a candidate never changes its outcome. */
                order_largest_first(det, ncand);
                job.ahead = 1, job.order = det->memo_order;
            }
            if (level->extremes_deferred) job.runs = det->runs;
            job.bits = det->level_bits, job.bit_stride = (level->lw + 63) / 64 + 1;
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
            job.prep = memo_job_for(det, config, level, npieces);
            job.prep.known_out = outputs->out;
            job.prep.known_centers = det->out_centers;
            job.prep.known_count = outputs->found < outputs->max_out ? outputs->found : outputs->max_out;
            job.prep.coverage_start = covered_prefix;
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
        /* A saved outline retains its original coordinate grid and terminal fit policy. */
        const int s = delayed ? det->fine_wholes[pending_index].stride : level_stride;
        const int last = delayed ? det->fine_wholes[pending_index].terminal : terminal_level;
        const int coverage_start = delayed ? 0 : covered_prefix;
        /* Corner-stage pieces first: a tag kept whole there is found as without necks. */
        int k = piece ? (ci - ncand < npieces - fine ? fine + ci - ncand : ci - ncand - (npieces - fine)) : 0;
        /* Redone levels decode only the pieces deferred until neck splitting. */
        if (!delayed && redo && (!piece || (k >= fine && det->pieces[k].work.candidate.fate != CANDIDATE_WAITING_FOR_NECKS))) continue;
        int t_minx, t_maxx, t_miny, t_maxy;
        napa_params strict_border;
        const napa_params *decode_params = params;
        vec2 rough[4];
        candidate_fit fit;
        image_view lin_view = view;
        const image_view *rview = &view;
        fit.frame_sides = 0;
        component *self = delayed ? &det->fine_wholes[pending_index].shape
                          : piece ? &det->pieces[k] : &det->cands[ci];
        int *candidate_fate = &self->work.candidate.fate;
        const int undersized_whole = !piece && base > 1 &&
            (self->maxx - self->minx + 1 < lo || self->maxy - self->miny + 1 < lo);
        const int bit_limit = undersized_whole ? 0 : -1;
        int extended_shape = 0;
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
        t_minx = self->minx, t_maxx = self->maxx, t_miny = self->miny, t_maxy = self->maxy;
        int bw = t_maxx - t_minx + 1, bh = t_maxy - t_miny + 1;
        /* Levels run fine to coarse; skip a blob whose centre a finer level already decoded. */
        double ccx = 0.5 * (self->minx + self->maxx) * s * sx + offx, ccy = 0.5 * (self->miny + self->maxy) * s * sy + offy;
        const double big_px = s * (bw * sx > bh * sy ? bw * sx : bh * sy);
        /* The earlier check ruled out the initial unsplit prefix; only appended centres
         * can cover this box now. The count guard also keeps pointer arithmetic off NULL. */
        int covered_count = outputs->found < outputs->max_out ? outputs->found : outputs->max_out;
        const cand_memo *pm = piece && pieces_prepared ? &det->memo[k] : NULL;
        const int piece_ready = pm && (pm->fit != -1 || pm->screen >= 0);
        const int pstart = piece_ready ? prior_piece_count : 0;
        const int covered = piece_ready ? pm->fit == PIECE_COVERED :
            covered_count > coverage_start &&
            covered_footprint(outputs->out + coverage_start, det->out_centers + coverage_start,
                              covered_count - coverage_start, ccx, ccy, 0.3 * big_px + 2.0);
        if (covered || (piece && outputs->piece_found > pstart &&
            covered_footprint(det->piece_out + pstart, det->piece_centers + pstart,
                              outputs->piece_found - pstart, ccx, ccy, 0.3 * big_px + 2.0))) {
            TRACE(5);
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
            PROF_MARK(PROF_QUAD);
            TRACE(6);
            *candidate_fate = CANDIDATE_ROUGH_REJECTED;
            continue;
        }
        /* The axis-aligned box grows when a thin tag rotates. Sparse or slender whole
         * proposals use quad-relative fill and compactness; pieces use box-relative area. */
        int low_box_fill = !piece_ready && best_area < 0.3 * bw * bh;
        extended_shape = !piece && whole_is_extended(base, s, last, undersized_whole, self, bw, bh, best_area);
        if ((piece && low_box_fill) || (extended_shape && extended_shape_rejected(self, pick, best_area, perim_q, params->min_tag_px < 16 && det->fam.width == 8))) {
            PROF_MARK(PROF_QUAD);
            TRACE(6);
            *candidate_fate = CANDIDATE_ROUGH_REJECTED;
            continue;
        }
        if (extended_shape) {
            /* Extended wholes retain rough rejection so their additional fitting
             * does not change split-piece eligibility. */
            *candidate_fate = CANDIDATE_ROUGH_REJECTED;
            if (covered_footprint(det->shape_out, det->shape_centers, outputs->shape_found,
                                  ccx, ccy, 0.3 * big_px + 2.0)) continue;
        }
        decode_params = candidate_decode_params(det, params, extended_shape, undersized_whole, &strict_border);
        PROF_MARK(PROF_QUAD);
        int regrown = 0, fitted;
        if (dm && dm->stage >= 0) { /* decode_whole_ahead's */
            fitted = dm->stage, regrown = dm->regrown;
            load_fit_geometry(&fit, &dm->fit);
            memcpy(rough, dm->rough, sizeof rough);
        } else {
            fitted = first_fit_stage(det, &view, config, self, pick, s, last, piece, undersized_whole, extended_shape, mm,
                                     rough, &fit, &regrown);
            if (fitted < 0) return -2;
        }
        if (!fitted) {
            PROF_MARK(PROF_FIT1);
            TRACE(7);
            *candidate_fate = extended_shape ? CANDIDATE_ROUGH_REJECTED : CANDIDATE_FIT_FAILED;
            continue;
        }
        /* The first fit is already within a fraction of a cell: decode now, with two bits of
         * slack, and spend the refinement passes only on quads that are tags. A random quad
         * passes this only about 1.5% of the time. */
        PROF_MARK(PROF_FIT1);
        /* Levels overlap, so a blob that failed to decode at a finer level often comes back at this one.
         * Cached early failures use the caller's thresholds: a fitted quad within 0.3 px fails
         * again, including when the new proposal requires a stricter border. (The rough quads can match while the fits differ: the window grows with s.) */
        if (failed_before(det, fit.fine, s, 0.3)) {
            PROF_MARK(PROF_DECODE1);
            TRACE(8);
            *candidate_fate = extended_shape ? CANDIDATE_ROUGH_REJECTED : CANDIDATE_DECODE_FAILED;
            continue;
        }
        decode_policy policy = {params, decode_params, shadow, piece, bit_limit};
        /* Capture in the ordered loop, including worker-prepared candidates,
         * after the ordinary coverage and failure-cache checks. */
        const int retry = det->recovery_capture && !det->recovery_failed && undersized_whole && !shadow;
        candidate_fit initial;
        if (retry) memcpy(&initial, &fit, sizeof initial);
        candidate_outcome computed;
        const candidate_outcome *outcome = &computed;
        if (mm && mm->ahead && (view.lens == NULL || take_lens_replay(det, mm->replay, 0))) {
            if (view.lens) LENS_REPLAY_COUNT(det, 5);
            outcome = &mm->outcome; /* decode_ahead's, from the same first fit (mm->fit == 1) */
        } else if (dm && dm->ahead && (view.lens == NULL || take_lens_replay(det, dm->replay, 1))) {
            if (view.lens) LENS_REPLAY_COUNT(det, 6);
            outcome = &dm->outcome; /* decode_whole_ahead's, from the same first fit */
        } else if (decode_and_refine(det, &view, &policy, &fit, rough,
                                     regrow_extent_for(regrown, shadow, piece, base, shaped, s, big_px), &computed,
                                     timer) < 0) {
            return -2;
        }
        if (retry && (!outcome->decoded || outcome->refined != REFINE_ACCEPTED))
            remember_recovery_fit(det, &initial);
        if (!outcome->decoded) {
            if (view.lens && outcome != &computed) LENS_REPLAY_COUNT(det, 7);
            TRACE(8);
            *candidate_fate = extended_shape ? CANDIDATE_ROUGH_REJECTED : CANDIDATE_DECODE_FAILED;
            /* Pieces only read the list. A stricter border failure also cannot prove
             * that an ordinary proposal at another level will fail the caller's check. */
            /* A failed initial decode leaves the first-fit corners intact. */
            if (!piece && !extended_shape && decode_params == params) remember_failure(det, fit.fine, s);
            continue;
        }
        const refinement_result rejected = outcome->refined;
        if (rejected) {
            int fate = rejected == REFINE_FIT_FAILED ? CANDIDATE_REFINE_FIT_FAILED : CANDIDATE_REFINE_DECODE_FAILED;
            TRACE(fate);
            if (rejected != REFINE_CUT_FAILED) *candidate_fate = extended_shape ? CANDIDATE_ROUGH_REJECTED : fate;
            continue;
        }
        napa_detection d = outcome->d;
        lin_view = outcome->view;
        rview = &lin_view;
        /* An undersized tag's limit as refine_decoded_candidate applied it: one bit under small_tag_one_bit. */
        const int limit = bit_limit == 0 && outcome->confirmed_one_bit ? 1 : bit_limit;
        if ((shadow && d.hamming != 0) || (limit >= 0 && d.hamming > limit)) continue;
        if (piece) {
            /* Pieces are many and mostly not tags: correct fewer bits (in tag36h11, three admitted
             * chance matches from random-payload grids), and keep them apart until the end. */
            *candidate_fate = extended_shape ? CANDIDATE_ROUGH_REJECTED : CANDIDATE_DECODED;
            if (d.hamming > det->fam.piece_hamming || already_found_footprint(det->piece_out, det->piece_centers, outputs->piece_found, &d)) continue;
            if ((size_t)outputs->piece_found == det->piece_out_capacity) {
                size_t cap = det->piece_out_capacity ? 2 * det->piece_out_capacity : 64;
                napa_detection *p = (napa_detection *)realloc(det->piece_out, cap * sizeof(napa_detection));
                if (p == NULL) return -2;
                det->piece_out = p;
                det->piece_out_capacity = cap;
            }
            if (!outputs->necks && !outputs->touching) outputs->touching = corners_touch(rview, &d, cells);
            if (!save_center(&det->piece_centers, &det->piece_center_capacity, outputs->piece_found, &d)) return -2;
            det->piece_out[outputs->piece_found++] = d;
            continue;
        }
        if (already_found_footprint(outputs->out, det->out_centers, outputs->found < outputs->max_out ? outputs->found : outputs->max_out, &d)) {
            TRACE(11);
            *candidate_fate = extended_shape ? CANDIDATE_ROUGH_REJECTED : CANDIDATE_DUPLICATE;
            continue;
        }
        if (extended_shape) {
            if (already_found_footprint(det->shape_out, det->shape_centers, outputs->shape_found, &d)) continue;
            if ((size_t)outputs->shape_found == det->shape_out_capacity) {
                size_t cap = det->shape_out_capacity ? 2 * det->shape_out_capacity : 64;
                if (cap < det->shape_out_capacity || cap > SIZE_MAX / sizeof(napa_detection)) return -2;
                napa_detection *p = (napa_detection *)realloc(det->shape_out, cap * sizeof(napa_detection));
                if (p == NULL) return -2;
                det->shape_out = p;
                det->shape_out_capacity = cap;
            }
            if (!save_center(&det->shape_centers, &det->shape_center_capacity, outputs->shape_found, &d)) return -2;
            det->shape_out[outputs->shape_found++] = d;
            TRACE(12);
            continue; /* No ordinary coverage, output count or restart decision changes. */
        }
        TRACE(12);
        *candidate_fate = CANDIDATE_DECODED;
        if ((split || watch) && !outputs->necks && !outputs->touching) outputs->touching = corners_touch(rview, &d, cells);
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
    PROF_MARK(PROF_BLOBS);
    return 0;
}

static int save_level_fates(napa_detector *det, pass_outputs *outputs, const candidate_level *level) {
    /* Keep this level's fates, in case the frame is redone with necks. */
    size_t n = (size_t)level->ncand + (size_t)level->npieces;
    if (outputs->fate_off + n > det->fate_capacity) {
        size_t cap = det->fate_capacity ? 2 * det->fate_capacity : 4096;
        while (cap < outputs->fate_off + n) cap *= 2;
        uint8_t *f = (uint8_t *)realloc(det->fates, cap);
        if (f == NULL) return -2;
        det->fates = f;
        det->fate_capacity = cap;
    }
    for (int ci = 0; ci < level->ncand; ci++) det->fates[outputs->fate_off + ci] = (uint8_t)det->cands[ci].work.candidate.fate;
    for (int k = 0; k < level->npieces; k++) det->fates[outputs->fate_off + level->ncand + k] = (uint8_t)det->pieces[k].work.candidate.fate;
    outputs->fates_kept = outputs->fate_off + n;
    return 0;
}

static int append_deferred_outputs(napa_detector *det, pass_outputs *outputs) {
    /* Append extended shapes after ordinary wholes and before optional pieces,
     * keeping the unsplit detection prefix stable. */
    for (int k = 0; k < outputs->shape_found && outputs->found < outputs->max_out; k++) {
        if (!already_found_footprint(outputs->out, det->out_centers, outputs->found, &det->shape_out[k])) {
            if (!save_center(&det->out_centers, &det->out_center_capacity, outputs->found, &det->shape_out[k])) return -2;
            outputs->out[outputs->found++] = det->shape_out[k];
        }
    }
    /* Pieces come last, so the other detections are unchanged by split_touching. */
    for (int k = 0; k < outputs->piece_found && outputs->found < outputs->max_out; k++) {
        if (!already_found_footprint(outputs->out, det->out_centers, outputs->found, &det->piece_out[k])) {
            if (!save_center(&det->out_centers, &det->out_center_capacity, outputs->found, &det->piece_out[k])) return -2;
            outputs->out[outputs->found++] = det->piece_out[k];
        }
    }
    return outputs->found < outputs->max_out ? outputs->found : outputs->max_out;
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

static int detect_pass(napa_detector *det, const uint8_t *img, int width, int height, int stride, const napa_params *params,
                napa_detection *out, int max_out, int found, int shadow) {
    if (det == NULL || img == NULL || (max_out > 0 && out == NULL)) return -1;
    if (stride < width || max_out < 0) return -1;
    if (width > NAPA_MAX_SIDE || height > NAPA_MAX_SIDE) return -1;
    if (!params_valid(params)) return -1;
    det->touching_seen = 0;
    if (width < 16 || height < 16) return 0;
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
#ifdef NAPA_PROFILE
    const int overlap = 0; /* the stage timers are one set for the process */
#else
    const int overlap = det->pool != NULL && !split && !shadow;
#endif
start:;
    outputs.fate_off = 0;
    level_sampling sampling = {NULL, 0, base, params->min_contrast, 0, 0};
    pass_timer timing, *timer = &timing;
    candidate_level ahead; /* the next level, once sampled alongside this one */
    int sampled_ahead = 0, assembled_ahead = 0, memo_ahead = 0; /* and assembled, and its pre-pass worked out */
    for (int s = base;; s *= 2) {
        candidate_level level;
        if (sampled_ahead) {
            level = ahead, sampled_ahead = 0;
        } else {
            level.s = s;
            level.lw = (pw + s - 1) / s;
            level.lh = (ph + s - 1) / s;
            level.last = (level.lw < NAPA_LAST * W / 8) || (level.lh < NAPA_LAST * W / 8);
            level.redo = s <= outputs.redone;
            if (sample_threshold_level(det, &config, &outputs, &sampling, &level, timer, NULL) != 0) return -2;
        }
        int memo_ready = 0;
        if (assembled_ahead) {
            cand_set_swap(det); /* the terminal level's candidates, in the spare set */
            keep_uncovered(det, &config, &outputs, &level, memo_ahead);
            memo_ready = memo_ahead, assembled_ahead = memo_ahead = 0;
        } else if (assemble_level_candidates(det, &config, &outputs, &level, timer) != 0) return -2;
        next_level_job next;
        memset(&next, 0, sizeof next);
        next.det = det, next.config = &config, next.outputs = &outputs, next.sampling = &sampling, next.level = &ahead;
        if (overlap && !level.last) {
            const int ns = s * 2;
            ahead.s = ns;
            ahead.lw = (pw + ns - 1) / ns;
            ahead.lh = (ph + ns - 1) / ns;
            ahead.last = (ahead.lw < NAPA_LAST * W / 8) || (ahead.lh < NAPA_LAST * W / 8);
            ahead.redo = ns <= outputs.redone;
        }
        if (process_level_candidates(det, &config, &outputs, &level, timer,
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
static int detect_ordinary(napa_detector *det, const uint8_t *img, int width, int height, int stride,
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

int napa_detect(napa_detector *det, const uint8_t *img, int width, int height, int stride,
                const napa_params *params, napa_detection *out, int max_out) {
    return detect_ordinary(det, img, width, height, stride, params, out, max_out);
}

/* Keep ordinary results first and untouched; recovery shares their coverage/duplicate checks.
 * Each pass resets its failed-quad cache: a failure under one threshold is not evidence for the other. */
int napa_detect_shadows_configured(napa_detector *det, const uint8_t *img, int width, int height, int stride,
                        const napa_params *params, napa_detection *out, int max_out, int shadow_min_tag_px) {
    if (params == NULL || (shadow_min_tag_px != 0 &&
        (shadow_min_tag_px < params->min_tag_px || shadow_min_tag_px < 8 || shadow_min_tag_px > 30000))) return -1;
    if (max_out > 0 && out == NULL) return -1;
    if (det == NULL) return -1;
    /* Recovery reuses the ordinary pass's tile extrema at each step whose samples match (sample_threshold_level). */
    for (int i = 0; i < 32; i++) det->saved[i].valid = 0;
    det->extrema_ready = 0;
    det->extrema_wanted = det->fam.piece_hamming >= 0;
    int n = detect_ordinary(det, img, width, height, stride, params, out, max_out);
    /* A shaped ordinary pass sampled other places than the recovery levels will: nothing of its can be reused. */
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

/* Soft decoding: a post-pass for tiny tags whose bits can't be read one by one. Each kept decode attempt is compared,
 * as a whole picture of the tag, against every code. See docs/detection.md for what it does and doesn't promise. */
typedef struct {
    float blur[NAPA_SOFT_SAMPLES][6];  /* how much each payload row or column reaches each row or column of samples */
    float base[NAPA_SOFT_AREA];        /* the tag with its payload cells at mid grey */
    float sigma[NAPA_SOFT_IDS];        /* each ID's template spread: rotating a tag doesn't change it */
    float nontag_sigma[NAPA_SOFT_NONTAGS];
    double free_fit[NAPA_SOFT_FIT][NAPA_SOFT_FIT]; /* inverse normal matrix for [1, base, each payload cell] */
} soft_bin;

struct soft_tables {
    float payload[NAPA_SOFT_CODES][36]; /* +1 white, -1 black, for every code in every rotation as observed */
    float nontag[NAPA_SOFT_NONTAGS][36];
    soft_bin bins[NAPA_SOFT_BINS];
};

static double normal_cdf(double x) { return 0.5 * (1 + erf(x / sqrt(2.0))); }

static inline double soft_position(int i) { return (i + 0.5) / 3 - 1; } /* in cells: the tag and its white ring span -1 to 9 */

static void soft_template(const soft_bin *B, const float p[36], float out[NAPA_SOFT_AREA]) {
    float across[NAPA_SOFT_SAMPLES][6];
    for (int r = 0; r < NAPA_SOFT_SAMPLES; r++) {
        for (int c = 0; c < 6; c++) {
            float v = 0;
            for (int k = 0; k < 6; k++) v += B->blur[r][k] * p[k * 6 + c];
            across[r][c] = v;
        }
    }
    for (int r = 0; r < NAPA_SOFT_SAMPLES; r++) {
        for (int c = 0; c < NAPA_SOFT_SAMPLES; c++) {
            float v = B->base[r * NAPA_SOFT_SAMPLES + c];
            for (int k = 0; k < 6; k++) v += across[r][k] * B->blur[c][k];
            out[r * NAPA_SOFT_SAMPLES + c] = v;
        }
    }
}

static float standardize(float *a, int n) {
    float mean = 0, squares = 0;
    for (int i = 0; i < n; i++) mean += a[i];
    mean /= (float)n;
    for (int i = 0; i < n; i++) a[i] -= mean, squares += a[i] * a[i];
    const float sigma = sqrtf(squares / (float)n);
    if (sigma > 1e-6f) for (int i = 0; i < n; i++) a[i] /= sigma;
    else for (int i = 0; i < n; i++) a[i] = 0;
    return sigma;
}

static float template_spread(const soft_bin *B, const float p[36]) {
    float t[NAPA_SOFT_AREA];
    soft_template(B, p, t);
    return standardize(t, NAPA_SOFT_AREA);
}

static void nontag_payload(int kind, float p[36]) {
    for (int r = 0; r < 6; r++) {
        for (int c = 0; c < 6; c++) {
            int white = 0;
            switch (kind) {
            case 1: white = c >= 3; break;
            case 2: white = c < 3; break;
            case 3: white = r < 3; break;
            case 4: white = r >= 3; break;
            case 5: white = (r < 3 && c < 3) || (r >= 3 && c >= 3); break;
            case 6: white = c >= 2 && c < 4; break;
            case 7: white = r >= 2 && r < 4; break;
            default: break; /* blank */
            }
            p[r * 6 + c] = white ? 1.0f : -1.0f;
        }
    }
}

typedef struct {
    float sum_base, projection[36];
} soft_projection;

/* Inverts a symmetric positive definite matrix in place by Gauss-Jordan elimination. */
static int invert_fit_matrix(double a[NAPA_SOFT_FIT][NAPA_SOFT_FIT]) {
    double m[NAPA_SOFT_FIT][2 * NAPA_SOFT_FIT];
    for (int r = 0; r < NAPA_SOFT_FIT; r++)
        for (int c = 0; c < NAPA_SOFT_FIT; c++) m[r][c] = a[r][c], m[r][NAPA_SOFT_FIT + c] = r == c;
    for (int p = 0; p < NAPA_SOFT_FIT; p++) {
        int pivot = p;
        for (int r = p + 1; r < NAPA_SOFT_FIT; r++) if (fabs(m[r][p]) > fabs(m[pivot][p])) pivot = r;
        if (fabs(m[pivot][p]) < 1e-12) return 0;
        if (pivot != p) for (int c = 0; c < 2 * NAPA_SOFT_FIT; c++) { double w = m[p][c]; m[p][c] = m[pivot][c]; m[pivot][c] = w; }
        const double scale = m[p][p];
        for (int c = 0; c < 2 * NAPA_SOFT_FIT; c++) m[p][c] /= scale;
        for (int r = 0; r < NAPA_SOFT_FIT; r++) {
            if (r == p) continue;
            const double f = m[r][p];
            if (f != 0) for (int c = 0; c < 2 * NAPA_SOFT_FIT; c++) m[r][c] -= f * m[p][c];
        }
    }
    for (int r = 0; r < NAPA_SOFT_FIT; r++)
        for (int c = 0; c < NAPA_SOFT_FIT; c++) a[r][c] = m[r][NAPA_SOFT_FIT + c];
    return 1;
}

static int soft_prepare_fit(soft_bin *B) {
    float *columns = (float *)malloc(NAPA_SOFT_FIT * NAPA_SOFT_AREA * sizeof *columns);
    if (columns == NULL) return 0;
    for (int i = 0; i < NAPA_SOFT_AREA; i++) columns[i] = 1, columns[NAPA_SOFT_AREA + i] = B->base[i];
    for (int k = 0; k < 36; k++)
        for (int r = 0; r < NAPA_SOFT_SAMPLES; r++)
            for (int c = 0; c < NAPA_SOFT_SAMPLES; c++)
                columns[(k + 2) * NAPA_SOFT_AREA + r * NAPA_SOFT_SAMPLES + c] = B->blur[r][k / 6] * B->blur[c][k % 6];
    for (int r = 0; r < NAPA_SOFT_FIT; r++) {
        for (int c = r; c < NAPA_SOFT_FIT; c++) {
            double v = 0;
            for (int i = 0; i < NAPA_SOFT_AREA; i++) v += (double)columns[r * NAPA_SOFT_AREA + i] * columns[c * NAPA_SOFT_AREA + i];
            B->free_fit[r][c] = B->free_fit[c][r] = v;
        }
    }
    free(columns);
    return invert_fit_matrix(B->free_fit);
}

/* The share of the freely fitted payload amplitude that contradicts the code. Blur leaves cell centres unreliable,
 * but a fit that knows the blur recovers each cell, and a real tag's cells then agree with its code almost entirely. */
static double soft_disagreement(const soft_bin *B, const soft_projection *P, const float code[36]) {
    double right[NAPA_SOFT_FIT], fit[NAPA_SOFT_FIT];
    right[0] = 0, right[1] = P->sum_base;
    for (int k = 0; k < 36; k++) right[k + 2] = P->projection[k];
    for (int r = 0; r < NAPA_SOFT_FIT; r++) {
        double v = 0;
        for (int c = 0; c < NAPA_SOFT_FIT; c++) v += B->free_fit[r][c] * right[c];
        fit[r] = v;
    }
    const double sign = fit[1] + 1e-9 >= 0 ? 1 : -1;
    double against = 0, amplitude = 0;
    for (int k = 0; k < 36; k++) {
        const double opposed = -code[k] * sign * fit[k + 2];
        if (opposed > 0) against += opposed;
        amplitude += fabs(fit[k + 2]);
    }
    return against / (amplitude > 1e-9 ? amplitude : 1e-9);
}

static int soft_prepare(napa_detector *det) {
    if (det->soft != NULL) return 1;
    soft_tables *T = (soft_tables *)malloc(sizeof *T);
    if (T == NULL) return 0;
    const family_layout *L = &det->fam;
    for (int t = 0; t < NAPA_SOFT_CODES; t++) {
        for (int k = 0; k < 36; k++) {
            const int r = L->cell[k] / L->grid - 1, c = L->cell[k] % L->grid - 1;
            T->payload[t][r * 6 + c] = (L->codes[t] >> (35 - k) & 1) ? 1.0f : -1.0f;
        }
    }
    for (int m = 0; m < NAPA_SOFT_NONTAGS; m++) nontag_payload(m, T->nontag[m]);
    for (int b = 0; b < NAPA_SOFT_BINS; b++) {
        soft_bin *B = &T->bins[b];
        const double blur = (b + NAPA_SOFT_FIRST_BIN) * 0.02;
        float full[NAPA_SOFT_SAMPLES][10], ring[10][10], row[NAPA_SOFT_SAMPLES][10];
        for (int r = 0; r < NAPA_SOFT_SAMPLES; r++) {
            for (int c = 0; c < 10; c++) {
                const double a = c - 1.0;
                full[r][c] = (float)(normal_cdf((soft_position(r) - a) / blur) - normal_cdf((soft_position(r) - a - 1) / blur));
            }
            for (int c = 0; c < 6; c++) B->blur[r][c] = full[r][c + 2];
        }
        for (int r = 0; r < 10; r++)
            for (int c = 0; c < 10; c++)
                ring[r][c] = (r == 0 || r == 9 || c == 0 || c == 9) ? 1.0f : (r >= 2 && r < 8 && c >= 2 && c < 8) ? 0.0f : -1.0f;
        for (int r = 0; r < NAPA_SOFT_SAMPLES; r++) {
            for (int c = 0; c < 10; c++) {
                float v = 0;
                for (int k = 0; k < 10; k++) v += full[r][k] * ring[k][c];
                row[r][c] = v;
            }
        }
        for (int r = 0; r < NAPA_SOFT_SAMPLES; r++) {
            for (int c = 0; c < NAPA_SOFT_SAMPLES; c++) {
                float v = 0;
                for (int k = 0; k < 10; k++) v += row[r][k] * full[c][k];
                B->base[r * NAPA_SOFT_SAMPLES + c] = v;
            }
        }
        for (int i = 0; i < NAPA_SOFT_IDS; i++) B->sigma[i] = 0;
        for (int t = 0; t < NAPA_SOFT_CODES; t++)
            if (B->sigma[L->ids[t]] == 0) B->sigma[L->ids[t]] = template_spread(B, T->payload[t]);
        for (int m = 0; m < NAPA_SOFT_NONTAGS; m++) B->nontag_sigma[m] = template_spread(B, T->nontag[m]);
        if (!soft_prepare_fit(B)) { free(T); return 0; }
    }
    det->soft = T;
    return 1;
}

static void soft_sample(const image_view *view, const vec2 q[4], float S[NAPA_SOFT_AREA]) {
    double H[9];
    square_to_quad(q, H);
    for (int r = 0; r < NAPA_SOFT_SAMPLES; r++) {
        for (int c = 0; c < NAPA_SOFT_SAMPLES; c++) {
            const vec2 p = project(H, soft_position(c) / 8, soft_position(r) / 8);
            S[r * NAPA_SOFT_SAMPLES + c] = (float)sample_bilinear(view, p.x, p.y);
        }
    }
    standardize(S, NAPA_SOFT_AREA);
}

static void soft_project(const soft_bin *B, const float S[NAPA_SOFT_AREA], soft_projection *P) {
    float by_row[NAPA_SOFT_SAMPLES][6];
    P->sum_base = 0;
    for (int i = 0; i < NAPA_SOFT_AREA; i++) P->sum_base += S[i] * B->base[i];
    for (int r = 0; r < NAPA_SOFT_SAMPLES; r++) {
        for (int j = 0; j < 6; j++) {
            float x = 0;
            for (int k = 0; k < NAPA_SOFT_SAMPLES; k++) x += S[r * NAPA_SOFT_SAMPLES + k] * B->blur[k][j];
            by_row[r][j] = x;
        }
    }
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j < 6; j++) {
            float x = 0;
            for (int r = 0; r < NAPA_SOFT_SAMPLES; r++) x += by_row[r][j] * B->blur[r][i];
            P->projection[i * 6 + j] = x;
        }
    }
}

static inline float soft_score(const soft_projection *P, const float p[36], float sigma) {
    float d = P->sum_base;
    for (int i = 0; i < 36; i++) d += p[i] * P->projection[i];
    return d / (NAPA_SOFT_AREA * sigma);
}

/* The best code over all rotations, and the best code of any other ID. */
static void soft_rank(const family_layout *L, const soft_tables *T, const soft_bin *B, const soft_projection *P, int *best_code,
                      float *best, float *rival) {
    float score[NAPA_SOFT_CODES];
    int top = 0;
    for (int t = 0; t < NAPA_SOFT_CODES; t++) {
        score[t] = soft_score(P, T->payload[t], B->sigma[L->ids[t]]);
        if (score[t] > score[top]) top = t;
    }
    float second = -9;
    for (int t = 0; t < NAPA_SOFT_CODES; t++)
        if (L->ids[t] != L->ids[top] && score[t] > second) second = score[t];
    *best_code = top, *best = score[top], *rival = second;
}

/* Twice the signed area when the quad is convex and wound positively; otherwise 0. */
static double convex_area(const vec2 q[4]) {
    double area = 0;
    for (int k = 0; k < 4; k++) {
        const vec2 a = q[k], b = q[(k + 1) & 3], c = q[(k + 2) & 3];
        if ((b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x) <= 0) return 0;
        area += a.x * b.y - b.x * a.y;
    }
    return area;
}

/* Twice the intersection area of two convex quads, each wound positively. */
static double quad_intersection(const vec2 a[4], const vec2 b[4]) {
    vec2 poly[12], next[12];
    int n = 4;
    memcpy(poly, a, 4 * sizeof *poly);
    for (int k = 0; k < 4 && n > 0; k++) {
        const vec2 e0 = b[k], e1 = b[(k + 1) & 3];
        int m = 0;
        for (int i = 0; i < n; i++) {
            const vec2 p = poly[i], s = poly[(i + 1) % n];
            const double dp = (e1.x - e0.x) * (p.y - e0.y) - (e1.y - e0.y) * (p.x - e0.x);
            const double ds = (e1.x - e0.x) * (s.y - e0.y) - (e1.y - e0.y) * (s.x - e0.x);
            if (dp >= 0) next[m++] = p;
            if ((dp >= 0) != (ds >= 0)) {
                const double f = dp / (dp - ds);
                next[m].x = p.x + f * (s.x - p.x), next[m].y = p.y + f * (s.y - p.y), m++;
            }
        }
        n = m;
        memcpy(poly, next, (size_t)n * sizeof *poly);
    }
    if (n < 3) return 0;
    double overlap = 0;
    for (int i = 0; i < n; i++) overlap += poly[i].x * poly[(i + 1) % n].y - poly[(i + 1) % n].x * poly[i].y;
    return fabs(overlap);
}

/* Intersection over union of two convex quads, each wound positively. */
static double quad_overlap(const vec2 a[4], const vec2 b[4]) {
    const double overlap = quad_intersection(a, b);
    const double total = convex_area(a) + convex_area(b) - overlap;
    return total > 0 ? overlap / total : 0;
}

/* A detection's corners, wound positively, or 0 if they aren't a convex quad. */
static int detection_quad(const napa_detection *d, vec2 q[4]) {
    for (int k = 0; k < 4; k++) q[k].x = d->corners[2 * k], q[k].y = d->corners[2 * k + 1];
    if (signed_area(q) < 0) { vec2 t = q[1]; q[1] = q[3]; q[3] = t; }
    return convex_area(q) > 0;
}

static int overlaps_found(const napa_detection *out, int n, const vec2 q[4]) {
    for (int i = 0; i < n; i++) {
        vec2 other[4];
        if (detection_quad(&out[i], other) && quad_overlap(q, other) >= 0.5) return 1;
    }
    return 0;
}

static int solve_8x8(double a[8][9], double x[8]) {
    for (int p = 0; p < 8; p++) {
        int pivot = p;
        for (int r = p + 1; r < 8; r++) if (fabs(a[r][p]) > fabs(a[pivot][p])) pivot = r;
        if (fabs(a[pivot][p]) < 1e-12) return 0;
        if (pivot != p) for (int q = 0; q < 9; q++) { double w = a[p][q]; a[p][q] = a[pivot][q]; a[pivot][q] = w; }
        for (int r = 0; r < 8; r++) {
            if (r == p) continue;
            const double f = a[r][p] / a[p][p];
            for (int q = p; q < 9; q++) a[r][q] -= f * a[p][q];
        }
    }
    for (int r = 0; r < 8; r++) x[r] = a[r][8] / a[r][r];
    return 1;
}

static float soft_correlation(const float *a, const float *b) {
    float d = 0;
    for (int i = 0; i < NAPA_SOFT_AREA; i++) d += a[i] * b[i];
    return d / NAPA_SOFT_AREA;
}

/* Gauss-Newton on the eight corner coordinates, pulling the sampled tag onto the winning code's picture. */
static void soft_align(const image_view *view, const float t[NAPA_SOFT_AREA], const vec2 start[4], double limit, vec2 out[4]) {
    double x[8], origin[8], kept[8];
    float now[NAPA_SOFT_AREA], moved[NAPA_SOFT_AREA], jacobian[8][NAPA_SOFT_AREA];
    for (int k = 0; k < 4; k++) x[2 * k] = start[k].x, x[2 * k + 1] = start[k].y;
    memcpy(origin, x, sizeof origin);
    memcpy(kept, x, sizeof kept);
    soft_sample(view, start, now);
    float best = soft_correlation(now, t);
    for (int iter = 0; iter < 4; iter++) {
        vec2 q[4];
        for (int k = 0; k < 4; k++) q[k].x = x[2 * k], q[k].y = x[2 * k + 1];
        for (int m = 0; m < 8; m++) {
            double *coordinate = m & 1 ? &q[m / 2].y : &q[m / 2].x;
            const double was = *coordinate;
            *coordinate = was + 0.25;
            soft_sample(view, q, moved);
            *coordinate = was;
            for (int i = 0; i < NAPA_SOFT_AREA; i++) jacobian[m][i] = (moved[i] - now[i]) / 0.25f;
        }
        double a[8][9], trace = 0, step[8];
        for (int r = 0; r < 8; r++) {
            for (int c = r; c < 8; c++) {
                double v = 0;
                for (int i = 0; i < NAPA_SOFT_AREA; i++) v += (double)jacobian[r][i] * jacobian[c][i];
                a[r][c] = a[c][r] = v;
            }
            double v = 0;
            for (int i = 0; i < NAPA_SOFT_AREA; i++) v += (double)jacobian[r][i] * (t[i] - now[i]);
            a[r][8] = v;
            trace += a[r][r];
        }
        for (int r = 0; r < 8; r++) a[r][r] += 1e-2 * trace / 8;
        if (!solve_8x8(a, step)) break;
        for (int m = 0; m < 8; m++) x[m] += step[m];
        for (int k = 0; k < 4; k++) {
            const double dx = x[2 * k] - origin[2 * k], dy = x[2 * k + 1] - origin[2 * k + 1], len = vec_length(dx, dy);
            if (len > limit) x[2 * k] = origin[2 * k] + dx * limit / len, x[2 * k + 1] = origin[2 * k + 1] + dy * limit / len;
        }
        for (int k = 0; k < 4; k++) q[k].x = x[2 * k], q[k].y = x[2 * k + 1];
        soft_sample(view, q, now);
        const float value = soft_correlation(now, t);
        if (value > best) best = value, memcpy(kept, x, sizeof kept);
    }
    for (int k = 0; k < 4; k++) out[k].x = kept[2 * k], out[k].y = kept[2 * k + 1];
}

typedef struct {
    vec2 q[4];
    int code, bin;
    float lead;
    double side, black, white;
} soft_accepted;

static int compare_soft_rounded(const void *a, const void *b) {
    const soft_candidate *x = (const soft_candidate *)a, *y = (const soft_candidate *)b;
    for (int k = 0; k < 8; k++) {
        const long l = lrintf(x->quad[k]), m = lrintf(y->quad[k]);
        if (l != m) return l < m ? -1 : 1;
    }
    return (x->order > y->order) - (x->order < y->order);
}

static int compare_soft_lead(const void *a, const void *b) {
    const soft_accepted *x = (const soft_accepted *)a, *y = (const soft_accepted *)b;
    return (x->lead < y->lead) - (x->lead > y->lead);
}

static int soft_pass(napa_detector *det, const image_view *view, napa_detection *out, int n, int max_out) {
    if (det->soft_count == 0 || n >= max_out) return n;
    if (!soft_prepare(det)) return -2;
    const family_layout *L = &det->fam;
    const soft_tables *T = det->soft;
    qsort(det->soft_candidates, det->soft_count, sizeof *det->soft_candidates, compare_soft_rounded);
    soft_accepted *accepted = (soft_accepted *)malloc(det->soft_count * sizeof *accepted);
    if (accepted == NULL) return -2;
    size_t count = 0;
    for (size_t index = 0; index < det->soft_count; index++) {
        const soft_candidate *e = &det->soft_candidates[index];
        if (index > 0) {
            const soft_candidate *before = &det->soft_candidates[index - 1];
            int same = 1;
            for (int k = 0; k < 8 && same; k++) same = lrintf(e->quad[k]) == lrintf(before->quad[k]);
            if (same) continue;
        }
        vec2 q[4];
        double side = 0;
        for (int k = 0; k < 4; k++) q[k].x = e->quad[2 * k], q[k].y = e->quad[2 * k + 1];
        for (int k = 0; k < 4; k++) side += 0.25 * vec_length(q[(k + 1) & 3].x - q[k].x, q[(k + 1) & 3].y - q[k].y);
        if (convex_area(q) <= 0 || overlaps_found(out, n, q)) continue;
        /* Many attempts land on one tag: one good reading is enough. */
        int known = 0;
        for (size_t j = 0; j < count && !known; j++) known = quad_overlap(q, accepted[j].q) >= 0.5;
        if (known) continue;
        int b = (int)floor(0.7 * 8 / side / 0.02 + 0.5) - NAPA_SOFT_FIRST_BIN;
        b = b < 0 ? 0 : b >= NAPA_SOFT_BINS ? NAPA_SOFT_BINS - 1 : b;
        const soft_bin *B = &T->bins[b];
        float S[NAPA_SOFT_AREA], best, rival;
        soft_projection P;
        int code;
        soft_sample(view, q, S);
        soft_project(B, S, &P);
        soft_rank(L, T, B, &P, &code, &best, &rival);
        if (!(best > NAPA_SOFT_MIN_NCC)) continue;
        const float gap = 1 - best > 1e-3f ? 1 - best : 1e-3f, lead = (best - rival) / gap;
        if (!(lead > NAPA_SOFT_MIN_LEAD)) continue;
        const float mid = 0.5f * (e->black + e->white), half = 0.5f * (e->white - e->black);
        float white_sum = 0, black_sum = 0;
        int white_cells = 0;
        for (int i = 0; i < 6; i++) {
            for (int j = 0; j < 6; j++) {
                float z = (e->grid[(i + 1) * 8 + j + 1] - mid) / half;
                z = z < -1.5f ? -1.5f : z > 1.5f ? 1.5f : z;
                if (T->payload[code][i * 6 + j] > 0) white_sum += z, white_cells++;
                else black_sum += z;
            }
        }
        if (white_cells == 0 || white_cells == 36) continue;
        if (!(white_sum / (float)white_cells - black_sum / (float)(36 - white_cells) >= NAPA_SOFT_MIN_SEPARATION)) continue;
        float nontag = -9;
        for (int m = 0; m < NAPA_SOFT_NONTAGS; m++) {
            const float v = soft_score(&P, T->nontag[m], B->nontag_sigma[m]);
            if (v > nontag) nontag = v;
        }
        if (!(best - nontag >= NAPA_SOFT_MIN_NONTAG_LEAD)) continue;
        soft_accepted *a = &accepted[count++];
        memcpy(a->q, q, sizeof q);
        a->code = code, a->bin = b, a->lead = lead, a->side = side, a->black = e->black, a->white = e->white;
    }
    qsort(accepted, count, sizeof *accepted, compare_soft_lead);
    for (size_t index = 0; index < count && n < max_out; index++) {
        const soft_accepted *a = &accepted[index];
        const soft_bin *B = &T->bins[a->bin];
        int clash = 0;
        for (size_t j = 0; j < index && !clash; j++) clash = quad_overlap(a->q, accepted[j].q) >= 0.5;
        if (clash) continue;
        /* Line the quad up with the winning code, then score it again from scratch: it must be the same code in the same rotation. */
        float t[NAPA_SOFT_AREA], S[NAPA_SOFT_AREA], best, rival;
        soft_projection P;
        vec2 q[4];
        int code;
        soft_template(B, T->payload[a->code], t);
        standardize(t, NAPA_SOFT_AREA);
        soft_align(view, t, a->q, a->side / 8 > 2 ? a->side / 8 : 2, q);
        if (convex_area(q) <= 0 || overlaps_found(out, n, q)) continue;
        soft_sample(view, q, S);
        soft_project(B, S, &P);
        soft_rank(L, T, B, &P, &code, &best, &rival);
        if (code != a->code || !(best > NAPA_SOFT_MIN_NCC)) continue;
        if (!(soft_disagreement(B, &P, T->payload[code]) <= NAPA_SOFT_MAX_DISAGREEMENT)) continue;
        double H[9], white_sum = 0, black_sum = 0;
        int white_cells = 0;
        const double threshold = 0.5 * (a->black + a->white);
        square_to_quad(q, H);
        for (int i = 0; i < 6; i++) {
            for (int j = 0; j < 6; j++) {
                const vec2 p = project(H, (j + 1.5) / 8, (i + 1.5) / 8);
                const double v = sample_bilinear(view, p.x, p.y);
                if (T->payload[code][i * 6 + j] > 0) white_sum += v - threshold, white_cells++;
                else black_sum += threshold - v;
            }
        }
        const double white_margin = white_sum / white_cells, black_margin = black_sum / (36 - white_cells);
        const int rot = L->rotations[code];
        napa_detection *d = &out[n++];
        for (int k = 0; k < 4; k++) {
            const vec2 c = q[(k - rot + 4) & 3];
            d->corners[2 * k] = c.x, d->corners[2 * k + 1] = c.y;
        }
        d->id = L->ids[code];
        d->hamming = NAPA_SOFT_DECODED;
        d->decision_margin = (float)(white_margin < black_margin ? white_margin : black_margin);
    }
    free(accepted);
    return n;
}

static int blocked_prepare(napa_detector *det) {
    if (det->blocked_codes != NULL) return 1;
    uint64_t *boards = (uint64_t *)malloc(NAPA_SOFT_CODES * sizeof *boards);
    if (boards == NULL) return 0;
    const family_layout *L = &det->fam;
    for (int t = 0; t < NAPA_SOFT_CODES; t++) {
        uint64_t board = 0;
        for (int k = 0; k < 36; k++)
            if (L->codes[t] >> (35 - k) & 1) board |= (uint64_t)1 << ((L->cell[k] / L->grid - 1) * 6 + L->cell[k] % L->grid - 1);
        boards[t] = board;
    }
    det->blocked_codes = boards;
    return 1;
}

/* The one code whose wrong cells a flat rectangle explains, or -1 if none does or more than one tag could. */
static int blocked_code(const napa_detector *det, const soft_candidate *e, int *x0_out, int *x1_out, int *y0_out, int *y1_out) {
    const float mid = 0.5f * (e->black + e->white), allowed = (float)(NAPA_BLOCKED_MAX_SPAN * (e->white - e->black > 1e-3f ? e->white - e->black : 1e-3f));
    uint64_t read = 0;
    for (int r = 0; r < 6; r++)
        for (int c = 0; c < 6; c++)
            if (e->grid[(r + 1) * 8 + c + 1] > mid) read |= (uint64_t)1 << (r * 6 + c);
    int found = -1;
    for (int t = 0; t < NAPA_SOFT_CODES; t++) {
        const uint64_t wrong = read ^ det->blocked_codes[t];
        const int count = napa_popcount64(wrong);
        if (count < NAPA_BLOCKED_MIN_WRONG || count > NAPA_BLOCKED_MAX_WRONG) continue;
        unsigned columns = 0;
        int y0 = -1, y1 = -1;
        for (int r = 0; r < 6; r++) {
            const unsigned row = (unsigned)(wrong >> (r * 6)) & 63u;
            if (row) { columns |= row; if (y0 < 0) y0 = r; y1 = r; }
        }
        /* columns isn't 0: at least NAPA_BLOCKED_MIN_WRONG bits are wrong. */
        const int x0 = napa_ctz64(columns), x1 = 63 - napa_clz64(columns);
        if ((x1 - x0 + 1) * (y1 - y0 + 1) > NAPA_BLOCKED_MAX_AREA) continue;
        float lo = HUGE_VALF, hi = -HUGE_VALF;
        for (int r = y0; r <= y1; r++)
            for (int c = x0; c <= x1; c++) {
                const float v = e->grid[(r + 1) * 8 + c + 1];
                lo = v < lo ? v : lo, hi = v > hi ? v : hi;
            }
        if (hi - lo > allowed) continue;
        if (found >= 0) return -1;
        found = t, *x0_out = x0, *x1_out = x1, *y0_out = y0, *y1_out = y1;
    }
    return found;
}

/* Tags with part of the payload hidden: run after every other pass. The winner gets the ordinary side fit, then must
 * explain its samples the same way from the fitted corners. */
static int blocked_pass(napa_detector *det, const image_view *view, const napa_params *params, napa_detection *out, int n, int max_out) {
    if (det->blocked_count == 0 || n >= max_out) return n;
    if (!blocked_prepare(det)) return -2;
    const family_layout *L = &det->fam;
    qsort(det->blocked_candidates, det->blocked_count, sizeof *det->blocked_candidates, compare_soft_rounded);
    for (size_t index = 0; index < det->blocked_count && n < max_out; index++) {
        const soft_candidate *e = &det->blocked_candidates[index];
        if (index > 0) {
            const soft_candidate *before = &det->blocked_candidates[index - 1];
            int same = 1;
            for (int k = 0; k < 8 && same; k++) same = lrintf(e->quad[k]) == lrintf(before->quad[k]);
            if (same) continue;
        }
        vec2 q[4], fine[4], refined[4];
        double side = 0, edge = 0;
        for (int k = 0; k < 4; k++) q[k].x = e->quad[2 * k], q[k].y = e->quad[2 * k + 1];
        for (int k = 0; k < 4; k++) side += 0.25 * vec_length(q[(k + 1) & 3].x - q[k].x, q[(k + 1) & 3].y - q[k].y);
        if (convex_area(q) <= 0 || overlaps_found(out, n, q)) continue;
        int x0, x1, y0, y1;
        const int code = blocked_code(det, e, &x0, &x1, &y0, &y1);
        if (code < 0) continue;
        const double cell = side / 8, reach = 0.45 * cell >= 1.5 ? 0.45 * cell : 1.5;
        if (!fit_sides(view, q, fine, reach, reach, params->min_contrast, 0, 8, &edge, NULL, 8, NULL)) continue;
        if (!fit_sides(view, fine, refined, reach, reach, params->min_contrast, 0, NAPA_FINAL_POINTS, &edge, NULL, 8, NULL)) continue;
        if (signed_area(refined) < 0) { vec2 t = refined[1]; refined[1] = refined[3]; refined[3] = t; }
        if (convex_area(refined) <= 0) continue;
        /* Read the fitted quad the way the decoder would, and ask the same question of what it sees. */
        soft_candidate probe;
        napa_detection unused;
        memset(&probe, 0, sizeof probe);
        det->grid_probe = &probe;
        decode_quad(det, view, refined, params, 0, &unused, NULL, NULL, NULL);
        det->grid_probe = NULL;
        if (!probe.order) continue;
        for (int k = 0; k < 4; k++) refined[k].x = probe.quad[2 * k], refined[k].y = probe.quad[2 * k + 1];
        if (blocked_code(det, &probe, &x0, &x1, &y0, &y1) != code || convex_area(refined) <= 0 || overlaps_found(out, n, refined)) continue;
        const float mid = 0.5f * (probe.black + probe.white);
        double white_sum = 0, black_sum = 0;
        int white_cells = 0, black_cells = 0;
        for (int r = 0; r < 6; r++) {
            for (int c = 0; c < 6; c++) {
                if (r >= y0 && r <= y1 && c >= x0 && c <= x1) continue;
                const float v = probe.grid[(r + 1) * 8 + c + 1];
                if (det->blocked_codes[code] >> (r * 6 + c) & 1) white_sum += v - mid, white_cells++;
                else black_sum += mid - v, black_cells++;
            }
        }
        const double white_margin = white_cells ? white_sum / white_cells : 0, black_margin = black_cells ? black_sum / black_cells : 0;
        const int rot = L->rotations[code];
        napa_detection *d = &out[n++];
        for (int k = 0; k < 4; k++) {
            const vec2 c = refined[(k - rot + 4) & 3];
            d->corners[2 * k] = c.x, d->corners[2 * k + 1] = c.y;
        }
        d->id = L->ids[code];
        d->hamming = NAPA_SOFT_DECODED;
        d->decision_margin = (float)(white_margin < black_margin ? white_margin : black_margin);
    }
    return n;
}

/* ---------------------------------------------------------------- input conversion */

/* OpenCV's BGR-to-grey weights, in 15-bit fixed point: cv2.cvtColor gives exactly these values. */
#define NAPA_GRAY_B 3735u
#define NAPA_GRAY_G 19235u
#define NAPA_GRAY_R 9798u

typedef struct {
    const uint8_t *src;
    uint8_t *dst;
    int width, height, stride, dst_stride, pixel_bytes, colour, chunks;
} gray_job;

static void gray_rows(void *arg, int k, int worker) {
    (void)worker;
    const gray_job *job = (const gray_job *)arg;
    const int y0 = (int)((long long)job->height * k / job->chunks), y1 = (int)((long long)job->height * (k + 1) / job->chunks);
    const int w = job->width, step = job->pixel_bytes;
#if defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
    /* Vector loads read every byte of their 16 pixels; a view's last pixel can end a byte or more early (its last
     * channel only), so the last pixel of each row is always left to the scalar loop. */
    const int vector_end = w - 1;
#endif
    for (int y = y0; y < y1; y++) {
        const uint8_t *s = job->src + (size_t)y * job->stride;
        uint8_t *d = job->dst + (size_t)y * job->dst_stride;
        int x = 0;
        if (!job->colour) { /* one byte of each pixel: a strided view, such as YUYV's luma */
#if defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
            if (step == 2)
                for (; x + 16 <= vector_end; x += 16) vst1q_u8(d + x, vld2q_u8(s + 2 * x).val[0]);
            else if (step == 3)
                for (; x + 16 <= vector_end; x += 16) vst1q_u8(d + x, vld3q_u8(s + 3 * x).val[0]);
            else if (step == 4)
                for (; x + 16 <= vector_end; x += 16) vst1q_u8(d + x, vld4q_u8(s + 4 * x).val[0]);
#endif
            for (; x < w; x++) d[x] = s[(size_t)x * step];
            continue;
        }
#if defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
        for (; x + 16 <= vector_end; x += 16) {
            uint8x16_t b, g, r;
            if (step == 3) {
                uint8x16x3_t p = vld3q_u8(s + 3 * x);
                b = p.val[0], g = p.val[1], r = p.val[2];
            } else {
                uint8x16x4_t p = vld4q_u8(s + 4 * x);
                b = p.val[0], g = p.val[1], r = p.val[2];
            }
            uint16x8_t parts[3][2] = {{vmovl_u8(vget_low_u8(b)), vmovl_u8(vget_high_u8(b))},
                                      {vmovl_u8(vget_low_u8(g)), vmovl_u8(vget_high_u8(g))},
                                      {vmovl_u8(vget_low_u8(r)), vmovl_u8(vget_high_u8(r))}};
            uint16x8_t half[2];
            for (int h = 0; h < 2; h++) {
                uint32x4_t lo = vmull_n_u16(vget_low_u16(parts[0][h]), NAPA_GRAY_B);
                uint32x4_t hi = vmull_n_u16(vget_high_u16(parts[0][h]), NAPA_GRAY_B);
                lo = vmlal_n_u16(lo, vget_low_u16(parts[1][h]), NAPA_GRAY_G);
                hi = vmlal_n_u16(hi, vget_high_u16(parts[1][h]), NAPA_GRAY_G);
                lo = vmlal_n_u16(lo, vget_low_u16(parts[2][h]), NAPA_GRAY_R);
                hi = vmlal_n_u16(hi, vget_high_u16(parts[2][h]), NAPA_GRAY_R);
                half[h] = vcombine_u16(vrshrn_n_u32(lo, 15), vrshrn_n_u32(hi, 15)); /* + 2^14, >> 15 */
            }
            vst1q_u8(d + x, vcombine_u8(vmovn_u16(half[0]), vmovn_u16(half[1])));
        }
#endif
        for (; x < w; x++) {
            const uint8_t *p = s + (size_t)x * step;
            d[x] = (uint8_t)((p[0] * NAPA_GRAY_B + p[1] * NAPA_GRAY_G + p[2] * NAPA_GRAY_R + 16384u) >> 15);
        }
    }
}

int napa_gray_from_pixels(napa_detector *det, const uint8_t *src, int width, int height, int stride, int pixel_bytes,
                          int colour, uint8_t *dst, int dst_stride) {
    if (src == NULL || dst == NULL || width < 1 || height < 1 || width > NAPA_MAX_SIDE || height > NAPA_MAX_SIDE) return -1;
    if (pixel_bytes < 1 || pixel_bytes > 4 || (colour && pixel_bytes < 3) || dst_stride < width) return -1;
    if (stride < (width - 1) * pixel_bytes + (colour ? 3 : 1)) return -1;
    const size_t pixels = (size_t)width * height;
    /* Copying one byte per pixel is all memory traffic: threads only help the arithmetic of colour. */
    const int chunks = colour && det != NULL && pool_for(det, pixels) ? det->threads * 2 : 1;
    gray_job job = {src, dst, width, height, stride, dst_stride, pixel_bytes, colour != 0, chunks};
    pool_run(chunks > 1 ? det->pool : NULL, gray_rows, &job, chunks);
    return 0;
}

int napa_set_threads(napa_detector *det, int threads) {
    if (det == NULL || threads < 1 || threads > NAPA_MAX_THREADS) return -1;
    if (threads == det->threads) return 0;
    napa_pool *pool = NULL;
    if (threads > 1 && (pool = pool_create(threads - 1)) == NULL) return -2;
    pool_destroy(det->pool);
    det->pool = pool, det->threads = threads;
    free_workers(det);
    if (threads > 1) make_workers(det, threads - 1);
    return 0;
}

int napa_set_tag_shape(napa_detector *det, int shape) {
    if (det == NULL || (shape != 0 && shape != NAPA_TAG_SHAPE_TALL && shape != NAPA_TAG_SHAPE_WIDE)) return -1;
    det->tag_shape = shape;
    return 0;
}

int napa_set_fast_lens_guide(napa_detector *det, int on) {
    if (det == NULL || (on != 0 && on != 1)) return -1;
    det->fast_lens_guide = on;
    return 0;
}

int napa_set_regrow_small_tags(napa_detector *det, int on) {
    if (det == NULL || (on != 0 && on != 1)) return -1;
    det->regrow_small_tags = on;
    return 0;
}

int napa_set_camera_gamma(napa_detector *det, double gamma) {
    if (det == NULL || !isfinite(gamma) || gamma < 1 || gamma > 4 || strcmp(det->fam.f->name, "tag36h11") != 0) return -1;
    det->has_camera_gamma = gamma > 1;
    for (int v = 0; v < 256; v++) det->linearize[v] = (uint8_t)(255.0 * pow(v / 255.0, gamma) + 0.5);
    return 0;
}

int napa_set_lens(napa_detector *det, int model, const double *intrinsics, const double *coefficients, int count) {
    if (det == NULL) return -1;
    if (model == NAPA_LENS_NONE) {
        memset(&det->lens, 0, sizeof det->lens);
        return 0;
    }
    if ((model != NAPA_LENS_BROWN_CONRADY && model != NAPA_LENS_FISHEYE) || intrinsics == NULL || coefficients == NULL) return -1;
    if (model == NAPA_LENS_FISHEYE ? count != 4 : count != 4 && count != 5 && count != 8 && count != 12 && count != 14) return -1;
    for (int i = 0; i < 5; i++)
        if (!isfinite(intrinsics[i])) return -1;
    for (int i = 0; i < count; i++)
        /* No real lens comes near 1e6; the limit keeps the distortion polynomials far from overflow. */
        if (!isfinite(coefficients[i]) || fabs(coefficients[i]) > 1e6) return -1;
    if (!(intrinsics[0] > 0) || !(intrinsics[1] > 0) || (count == 14 && (coefficients[12] != 0 || coefficients[13] != 0))) return -1;
    napa_lens L;
    memset(&L, 0, sizeof L);
    L.model = model, L.fx = intrinsics[0], L.fy = intrinsics[1], L.cx = intrinsics[2], L.cy = intrinsics[3];
    L.skew = model == NAPA_LENS_FISHEYE ? intrinsics[4] : 0; /* OpenCV's standard model ignores it */
    for (int i = 0; i < count && i < 12; i++) L.k[i] = coefficients[i];
    L.rational = L.k[5] != 0 || L.k[6] != 0 || L.k[7] != 0;
    L.prism = L.k[8] != 0 || L.k[9] != 0 || L.k[10] != 0 || L.k[11] != 0;
    memset(&det->lens_cache, 0, sizeof det->lens_cache);
    L.memo = &det->lens_cache;
    det->lens = L;
    return 0;
}

int napa_border_bias_cells(napa_detector *det, const uint8_t *img, int width, int height, int stride, const napa_params *params,
                           const double corners[8], double *bias_cells, double *edge_cells) {
    if (det == NULL || img == NULL || corners == NULL || bias_cells == NULL || !params_valid(params) ||
        width < 2 || height < 2 || width > NAPA_MAX_SIDE || height > NAPA_MAX_SIDE || stride < width) return -1;
    for (int k = 0; k < 8; k++)
        if (!isfinite(corners[k])) return -1;
    const image_view view = {img, width, height, stride, det->fam.f->reversed, NULL}; /* measured in pixels, as given */
    vec2 q[4];
    double side = 0, delta = NAN, disagreement = 0;
    for (int k = 0; k < 4; k++) q[k].x = corners[2 * k], q[k].y = corners[2 * k + 1];
    if (signed_area(q) < 0) { vec2 t = q[1]; q[1] = q[3]; q[3] = t; }
    for (int k = 0; k < 4; k++) side += 0.25 * vec_length(q[(k + 1) & 3].x - q[k].x, q[(k + 1) & 3].y - q[k].y);
    edge_levels levels;
    napa_detection unused;
    levels.black = 255, levels.white = 0;
    decode_quad(det, &view, q, params, 0, &unused, NULL, &levels, NULL);
    if (!(levels.black < levels.white)) return 1;
    border_bias(&det->fam, &view, q, levels.black, levels.white, &delta, &disagreement);
    if (!isfinite(delta)) return 1;
    const double cell = side / det->fam.width;
    *bias_cells = delta / cell;
    if (edge_cells != NULL) {
        /* The blur of the tag's outer edges: profiles reach most of a cell each way, so wide blur is not cut short. */
        vec2 fitted[4];
        double edge_w = 0, reach = 0.75 * cell + 1.0;
        *edge_cells = fit_sides(&view, q, fitted, reach, reach, params->min_contrast, 0, 8, &edge_w, NULL, det->fam.width, NULL) && edge_w > 0
                          ? edge_w / cell : NAN;
    }
    return 0;
}

/* An addition may not replace an ordinary tag, even if their decoded IDs
 * differ. Check the intersection against the smaller footprint. */
static int recovery_duplicate(const napa_detection *out, int n, const napa_detection *d) {
    vec2 q[4], center;
    double aspect, side;
    if (!detection_quad(d, q)) return 1;
    recovery_geometry(q, &aspect, &side, &center);
    const double area = convex_area(q);
    for (int i = 0; i < n; i++) {
        vec2 other[4], other_center;
        if (!detection_quad(&out[i], other)) continue;
        recovery_geometry(other, &aspect, &side, &other_center);
        const double dx = center.x - other_center.x, dy = center.y - other_center.y;
        if (d->id == out[i].id && dx * dx + dy * dy <= 4) return 1;
        const double other_area = convex_area(other);
        if (quad_intersection(q, other) >= 0.5 * (area < other_area ? area : other_area)) return 1;
    }
    return 0;
}

static int replay_small_candidates(napa_detector *det, const image_view *view, const napa_params *params,
                                   napa_detection *out, int n, int max_out) {
    if (!det->recovery_count || n >= max_out) return n;
    napa_params retry_params = *params;
    retry_params.max_hamming = 2;
    if (retry_params.min_border_cells < 22) retry_params.min_border_cells = 22;
    const decode_policy policy = {params, &retry_params, 0, 0, 2};
    /* Keep the ordinary pass's lens memo for the next frame. Recovery can replace it with
     * a nearby candidate whose straightness decision would then affect ordinary detection. */
    lens_memo ordinary_lens;
    if (view->lens) ordinary_lens = det->lens_cache;
    det->recovery_support = out;
    for (size_t i = 0; i < det->recovery_count && n < max_out; i++) {
        const recovery_fit *saved = &det->recovery_fits[i];
        candidate_fit fit;
        memcpy(fit.fine, saved->fine, sizeof fit.fine);
        fit.reach = saved->reach, fit.edge_w = saved->edge_w, fit.frame_sides = saved->frame_sides;
        candidate_outcome result;
        pass_timer timer = {0};
        /* The first fit already exists. A retry does not regrow a component. */
        if (decode_and_refine(det, view, &policy, &fit, saved->fine, 0, &result, &timer) < 0) {
            n = -2;
            break;
        }
        if (result.decoded && result.refined == REFINE_ACCEPTED && result.d.hamming <= 2 &&
            !recovery_duplicate(out, n, &result.d)) out[n++] = result.d;
    }
    det->recovery_support = NULL;
    if (view->lens) det->lens_cache = ordinary_lens;
    return n;
}

int napa_detect_options(napa_detector *det, const uint8_t *img, int width, int height, int stride,
                        const napa_params *params, napa_detection *out, int max_out, int recover_shadows,
                        int shadow_min_tag_px, unsigned options) {
    const unsigned known = NAPA_OPTION_SOFT_DECODE | NAPA_OPTION_ALIGN_CORNERS | NAPA_OPTION_RECOVER_SMALL_TAGS;
    if (det == NULL || (recover_shadows != 0 && recover_shadows != 1) || (options & ~known) != 0 ||
        strcmp(det->fam.f->name, "tag36h11") != 0) return -1;
    const int soft = (options & NAPA_OPTION_SOFT_DECODE) != 0;
    const int recover_small = (options & NAPA_OPTION_RECOVER_SMALL_TAGS) != 0 &&
        params != NULL && params->max_hamming >= 2 && max_out > 0;
    const int align = (options & NAPA_OPTION_ALIGN_CORNERS) != 0;
    det->align_corners = align;
    det->soft_count = 0, det->blocked_count = 0, det->soft_failed = 0, det->soft_capturing = soft;
    det->recovery_count = 0, det->recovery_failed = 0, det->recovery_capture = recover_small;
    int n = recover_shadows ? napa_detect_shadows_configured(det, img, width, height, stride, params, out, max_out, shadow_min_tag_px)
                            : napa_detect(det, img, width, height, stride, params, out, max_out);
    det->soft_capturing = 0, det->recovery_capture = 0, det->align_corners = 0;
    const image_view view = {img, width, height, stride, 0, det->lens.model ? &det->lens : NULL};
    if (n >= 0 && (det->soft_failed || det->recovery_failed)) n = -2;
    if (n >= 0 && soft) {
        n = soft_pass(det, &view, out, n, max_out);
        if (n >= 0) n = blocked_pass(det, &view, params, out, n, max_out);
    }
    if (n >= 0 && recover_small) {
        det->align_corners = align;
        n = replay_small_candidates(det, &view, params, out, n, max_out);
        det->align_corners = 0;
    }
    det->recovery_support_count = 0;
    return n;
}

int napa_detect_soft(napa_detector *det, const uint8_t *img, int width, int height, int stride,
                     const napa_params *params, napa_detection *out, int max_out, int recover_shadows,
                     int shadow_min_tag_px) {
    return napa_detect_options(det, img, width, height, stride, params, out, max_out, recover_shadows, shadow_min_tag_px, NAPA_OPTION_SOFT_DECODE);
}

/* setuptools links every extension with a module-init export on Windows. The library is loaded
 * with ctypes, never imported, so this placeholder only satisfies the linker. */
NAPA_API void *PyInit__napa_core(void) { return 0; }
