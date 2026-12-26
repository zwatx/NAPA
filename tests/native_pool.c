/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* The worker pool behind napa_set_threads: every index runs exactly once per job, on a thread numbered from 0 (the
 * caller) to the pool's worker count, across many back-to-back jobs, thread counts, resizes and teardown. Banded
 * labelling gives the serial pass's runs and components at every thread count, row pairs included. */
#ifdef NDEBUG
#error "The pool checks require assertions"
#endif
#ifndef NAPA_YIELD_MIN_PIXELS
#define NAPA_YIELD_MIN_PIXELS 1
#endif
#ifndef NAPA_YIELD_PAR_GATHER_PIXELS
#define NAPA_YIELD_PAR_GATHER_PIXELS 1
#endif
#include "../src/napa_vision/_native/napa_core.c"
#include <assert.h>
#include <stdio.h>

typedef struct {
    int hits[512];
    int worker[512]; /* the thread that ran each index */
    long long sum;
    napa_pool *pool;
    int saw_idle;
    napa_mutex_t lock;
} tally;

static void count(void *ctx, int index, int worker) {
    tally *t = (tally *)ctx;
    t->hits[index]++; /* each index is owned by exactly one runner: no race if the pool is right */
    t->worker[index] = worker;
    const int idle = t->pool != NULL && !pool_busy(t->pool);
    volatile long long spin = 0;
    for (int k = 0; k < (index * 7919) % 2000; k++) spin += k; /* uneven work */
    napa_mutex_lock(&t->lock);
    t->sum += index;
    t->saw_idle += idle;
    napa_mutex_unlock(&t->lock);
}

static uint32_t seed = 1291;
static uint32_t rnd(void) { return seed = seed * 1664525u + 1013904223u; }

/* Fill the level: random bytes, sparse or dense dark specks (many diagonal contacts, so many row pairs kept
 * as single rows), or blocks of specks on flat ground. */
static void fill_level(uint8_t *level, int w, int h, int mode) {
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            uint8_t v;
            if (mode == 0) v = (uint8_t)(rnd() >> 24);
            else if (mode == 1) v = rnd() % 5 == 0 ? 0 : 255;
            else if (mode == 2) v = rnd() % 2 ? 20 : 230;
            else v = ((x / 23 + y / 17) & 1) ? (rnd() % 3 ? 200 : 10) : 128;
            level[(size_t)y * w + x] = v;
        }
}

/* Banded threshold_level at 2-8 threads against the serial pass (threshold_rows): ordinary, shadow, and ordinary with
 * half tiles (level_half). */
static void check_banded_labels(void) {
    static const int sizes[][2] = {{320, 320}, {385, 257}, {640, 160}, {129, 777}, {1000, 101}, {64, 1601}};
    long cases = 0, boundaries = 0, single_above = 0, single_below = 0, joined = 0;
    for (int s = 0; s < (int)(sizeof sizes / sizeof sizes[0]); s++) {
        const int w = sizes[s][0], h = sizes[s][1], tw = (w + 3) / 4, th = (h + 3) / 4;
        const size_t pixels = (size_t)w * h;
        assert(pixels >= NAPA_THREAD_MIN_SAMPLES && th / 4 >= 2);
        for (int mode = 0; mode < 4; mode++)
            for (int regional = 0; regional < 2; regional++)
                for (int kind = 0; kind < 3; kind++)
                    for (int factor = 1; factor <= 4; factor++) {
                        const int shadow = kind == 1;
                        napa_detector *det = napa_create();
                        assert(det != NULL && ensure_buffers(det, pixels, (size_t)tw * th, (size_t)w, pixels / 2 + (size_t)h + 1) == 0);
                        fill_level(det->level, w, h, mode);
                        const int cols = regional ? (w * factor + 63) / 64 : 1;
                        const int rows = regional ? (h * factor + 63) / 64 : 1;
                        det->floors = (uint8_t *)malloc((size_t)cols * rows);
                        assert(det->floors != NULL);
                        for (int i = 0; i < cols * rows; i++) det->floors[i] = (uint8_t)(regional ? rnd() % 60 : 8);
                        det->floor_cols = cols, det->floor_rows = rows, det->floor_uniform = !regional;
                        det->level_half = kind == 2;
                        const int n = threshold_rows(det, w, h, factor, 0, shadow);
                        assert(n > 0);
                        napa_run *runs = (napa_run *)malloc((size_t)n * sizeof(napa_run));
                        int32_t *roots = (int32_t *)malloc((size_t)n * sizeof(int32_t));
                        assert(runs != NULL && roots != NULL);
                        memcpy(runs, det->runs, (size_t)n * sizeof(napa_run));
                        for (int i = 0; i < n; i++) roots[i] = find_root(det->parent, i);
                        for (int threads = 2; threads <= 8; threads++) {
                            assert(napa_set_threads(det, threads) == 0);
                            assert(threshold_level(det, w, h, factor, 0, shadow) == n);
                            for (int i = 0; i < n; i++) {
                                const napa_run *a = &det->runs[i], *b = &runs[i];
                                if (a->x0 != b->x0 || a->x1 != b->x1 || a->y != b->y || (!shadow && a->rows != b->rows)) {
                                    fprintf(stderr, "%dx%d mode %d regional %d kind %d threads %d: run %d differs\n", w, h,
                                            mode, regional, kind, threads, i);
                                    exit(1);
                                }
                            }
                            for (int i = 0; i < n; i++) assert(find_root(det->parent, i) == roots[i]);
                            int bands = threads * 3 < th / 4 ? threads * 3 : th / 4;
                            for (int k = 1; k < bands && !shadow; k++) {
                                const int y = det->bands[k].ty0 * TILE;
                                int above = 0, below = 0, across = 0;
                                for (int i = 0; i < n; i++) {
                                    above |= runs[i].y == y - 1;
                                    below |= runs[i].y == y + 1;
                                    across |= runs[i].y == y && roots[i] < i && runs[roots[i]].y < y;
                                }
                                boundaries++, single_above += above, single_below += below, joined += across;
                            }
                            cases++;
                        }
                        free(runs), free(roots);
                        napa_destroy(det);
                }
    }
    assert(single_above && single_below && joined);
    printf("%ld banded labelling cases match the serial pass (%ld row-pair band boundaries: %ld joined, %ld kept "
           "single rows above, %ld below)\n", cases, boundaries, joined, single_above, single_below);
}

typedef struct {
    napa_pool *pool;
    int saw_done_at_zero;
} others_done_job;

static void others_done_work(void *ctx, int index, int worker) {
    (void)worker;
    others_done_job *j = (others_done_job *)ctx;
    if (index == 0) {
        const uint64_t t0 = napa_mono_ns();
        for (;;) {
            if (pool_others_done(j->pool)) {
                j->saw_done_at_zero = 1;
                break;
            }
            if (t0 != 0 && napa_mono_ns() - t0 > 500000000ULL) break;
        }
    } else {
        volatile int s = 0;
        for (int k = 0; k < 200; k++) s += k;
    }
}

/* Partial-start threshold_banded_from (used when sample_next_level yields mid-frame) matches the serial pass
 * for both multi-band and bands < 2 fallback tails, and pool_others_done becomes true once peers finish. */
static void check_partial_banded_labels(void) {
    napa_pool *pool = pool_create(3);
    assert(pool != NULL);
    for (int round = 0; round < 32; round++) {
        others_done_job j = {pool, 0};
        pool_run(pool, others_done_work, &j, 8);
        assert(j.saw_done_at_zero == 1);
    }
    pool_destroy(pool);

    static const int sizes[][2] = {{320, 320}, {385, 257}, {640, 160}};
    static const int starts[] = {0, 4, 12, 24, 36};
    long cases = 0;
    for (int s = 0; s < (int)(sizeof sizes / sizeof sizes[0]); s++) {
        const int w = sizes[s][0], h = sizes[s][1], tw = (w + 3) / 4, th = (h + 3) / 4;
        const size_t pixels = (size_t)w * h;
        for (int mode = 0; mode < 4; mode++)
            for (int kind = 0; kind < 3; kind++) {
                const int shadow = kind == 1;
                napa_detector *det = napa_create();
                assert(det != NULL && ensure_buffers(det, pixels, (size_t)tw * th, (size_t)w, pixels / 2 + (size_t)h + 1) == 0);
                fill_level(det->level, w, h, mode);
                det->floors = (uint8_t *)malloc(1);
                assert(det->floors != NULL);
                det->floors[0] = 8;
                det->floor_cols = det->floor_rows = det->floor_uniform = 1;
                det->level_half = kind == 2;
                const int n = threshold_rows(det, w, h, 1, 0, shadow);
                assert(n > 0);
                napa_run *runs = (napa_run *)malloc((size_t)n * sizeof(napa_run));
                int32_t *roots = (int32_t *)malloc((size_t)n * sizeof(int32_t));
                assert(runs != NULL && roots != NULL);
                memcpy(runs, det->runs, (size_t)n * sizeof(napa_run));
                for (int i = 0; i < n; i++) roots[i] = find_root(det->parent, i);
                assert(napa_set_threads(det, 4) == 0);
                for (int si = 0; si < (int)(sizeof starts / sizeof starts[0]); si++) {
                    const int start_ty = starts[si] < th ? starts[si] : th - 2;
                    label_context ctx = label_context_for(det);
                    det->diag_n = det->neck_n = 0;
                    const int prefix = start_ty > 0 ? threshold_context(&ctx, NULL, w, h, 1, 0, shadow, 0, start_ty, 0) : 0;
                    assert(prefix >= 0);
                    const int got = threshold_banded_from(det, w, h, 1, shadow, NULL, start_ty, prefix, 1);
                    assert(got == n);
                    for (int i = 0; i < n; i++) {
                        const napa_run *a = &det->runs[i], *b = &runs[i];
                        assert(a->x0 == b->x0 && a->x1 == b->x1 && a->y == b->y && (shadow || a->rows == b->rows));
                        assert(find_root(det->parent, i) == roots[i]);
                    }
                    cases++;
                }
                free(runs), free(roots);
                napa_destroy(det);
            }
    }
    printf("%ld partial-start banded labelling cases match the serial pass\n", cases);
}

/* Two threads driving one pool at once (a detector misused from two threads): neither may hang, and each
 * job still runs every one of its indices exactly once (the second caller runs alone). */
typedef struct {
    napa_pool *pool;
    tally t;
    int failures;
} contender;

#if defined(_WIN32)
static DWORD WINAPI contend(LPVOID arg) {
#else
static void *contend(void *arg) {
#endif
    contender *c = (contender *)arg;
    for (int round = 0; round < 400; round++) {
        int n = 2 + round % 97;
        memset(c->t.hits, 0, sizeof c->t.hits);
        c->t.sum = 0;
        pool_run(c->pool, count, &c->t, n);
        for (int i = 0; i < n; i++) c->failures += c->t.hits[i] != 1;
        c->failures += c->t.sum != (long long)n * (n - 1) / 2;
    }
    return 0;
}

static int contended_runs(void) {
    napa_pool *pool = pool_create(3);
    assert(pool != NULL);
    static contender c[2];
    for (int k = 0; k < 2; k++) {
        c[k].pool = pool, c[k].failures = 0;
        napa_mutex_init(&c[k].t.lock);
    }
#if defined(_WIN32)
    HANDLE other = CreateThread(NULL, 0, contend, &c[1], 0, NULL);
    contend(&c[0]);
    WaitForSingleObject(other, INFINITE);
    CloseHandle(other);
#else
    pthread_t other;
    assert(pthread_create(&other, NULL, contend, &c[1]) == 0);
    contend(&c[0]);
    pthread_join(other, NULL);
#endif
    pool_destroy(pool);
    for (int k = 0; k < 2; k++) napa_mutex_destroy(&c[k].t.lock);
    return c[0].failures + c[1].failures;
}

typedef struct {
    napa_pool *pool;
    int max_t;
    int init_n;
    int ext1, ext2;
    int hits[256];
    int worker[256];
    int over_cap;
    int saw_idle;
    napa_mutex_t lock;
} cap_job;

static void cap_work(void *ctx, int index, int worker) {
    cap_job *j = (cap_job *)ctx;
    j->hits[index]++;
    j->worker[index] = worker;
    const int bad_worker = worker < 0 || worker >= j->max_t;
    const int idle = j->max_t > 1 && j->init_n > 1 && !pool_busy(j->pool);
    if (index == 0 && j->ext1 > 0) pool_extend(j->pool, j, j->ext1);
    volatile long long spin = 0;
    for (int k = 0; k < (index * 3571) % 1500; k++) spin += k;
    if (index == j->init_n - 1 && j->ext2 > 0) pool_extend(j->pool, j, j->ext2);
    if (bad_worker || idle) {
        napa_mutex_lock(&j->lock);
        j->over_cap += bad_worker;
        j->saw_idle += idle;
        napa_mutex_unlock(&j->lock);
    }
}

/* Capped dispatch + pool_extend: helpers above max_threads stay parked and are never admitted even after extend,
 * and alternating capped/uncapped jobs never miss a wake-up. */
static void check_pool_caps_and_extend(void) {
    static const int caps[] = {2, 2, 8, 3, 1, 4, 2, 8, 5, 2, 3, 8};
    napa_pool *pool = pool_create(7);
    assert(pool != NULL);
    cap_job j;
    napa_mutex_init(&j.lock);
    j.pool = pool;
    long runs = 0;
    for (int round = 0; round < 240; round++) {
        const int max_t = caps[round % (int)(sizeof caps / sizeof caps[0])];
        const int init_n = 2 + (round * 7) % 31;
        const int ext1 = (round % 3) ? 24 : 0;
        const int ext2 = (round % 2) ? 16 : 0;
        const int total = max_t > 1 ? init_n + ext1 + ext2 : init_n;
        memset(j.hits, 0, sizeof j.hits);
        memset(j.worker, 0, sizeof j.worker);
        j.max_t = max_t, j.init_n = init_n, j.ext1 = ext1, j.ext2 = ext2;
        j.over_cap = 0, j.saw_idle = 0;
        pool_run_max(pool, cap_work, &j, init_n, max_t);
        assert(!pool_busy(pool) && j.over_cap == 0 && j.saw_idle == 0);
        for (int i = 0; i < 256; i++) assert(j.hits[i] == (i < total));
        for (int i = 0; i < total; i++) assert(j.worker[i] >= 0 && j.worker[i] < max_t);
        runs++;
    }
    napa_mutex_destroy(&j.lock);
    pool_destroy(pool);
    printf("%ld capped pool_run_max + pool_extend jobs passed\n", runs);
}

static void check_bw_probe(void) {
    /* 1. Fast copy (< 80 us, < 1.5 ns/work): never marks mem_bound even if fewer threads match wall time. */
    napa_bw_probe p;
    memset(&p, 0, sizeof p);
    for (int step = 0; step < 30 && p.state != 2; step++) {
        (void)bw_pick_threads(4, &p, 2);
        bw_record(&p, 50000, 20000, 2, 3, 1.02, 2, 3);
    }
    assert(p.state == 2 && p.mem_bound == 0);

    /* 2. Slow DRAM-bound copy (>= 80 us, >= 1.5 ns/work) with a 10x single-frame preemption spike on 1 of 3 pairs:
     * per-pair median ignores the spike, steps down to cap=2, and marks mem_bound=1. */
    memset(&p, 0, sizeof p);
    for (int step = 0; step < 30 && p.state != 2; step++) {
        const int t = bw_pick_threads(4, &p, 2);
        const int spike = (step == 3 || step == 9);
        const uint64_t ns = spike ? 3000000ULL : (t == 4 ? 300000ULL : 298000ULL);
        bw_record(&p, 100000, ns, 2, 3, 1.02, 2, 3);
    }
    assert(p.state == 2 && p.cap == 2 && p.mem_bound == 1);

    /* 3. Compute-scaling workload (4T clearly faster than 3T): stays at cap=4, mem_bound=0. */
    memset(&p, 0, sizeof p);
    for (int step = 0; step < 30 && p.state != 2; step++) {
        const int t = bw_pick_threads(4, &p, 2);
        const uint64_t ns = t == 4 ? 200000ULL : 270000ULL;
        bw_record(&p, 100000, ns, 2, 3, 1.02, 2, 3);
    }
    assert(p.state == 2 && p.cap == 4 && p.mem_bound == 0);

    /* 4. That choice stands for NAPA_BW_KEEP_USES uses, then is measured again and follows the machine. */
    for (int k = 0; k < NAPA_BW_KEEP_USES; k++) assert(bw_pick_threads(4, &p, 2) == 4 && p.state == 2);
    for (int step = 0; step < 30 && (step == 0 || p.state != 2); step++) {
        const int t = bw_pick_threads(4, &p, 2);
        bw_record(&p, 100000, t == 4 ? 300000ULL : 298000ULL, 2, 3, 1.02, 2, 3);
    }
    assert(p.state == 2 && p.cap == 2 && p.mem_bound == 1);
}

/* End-to-end forced cooperative yield parity: with NAPA_YIELD_MIN_PIXELS=1, multi-level detection triggers
 * sample_next_level bail-out + finish_next_level seam joins and must match 1-thread output bit-for-bit. */
static void check_forced_yield_e2e(void) {
    static const int dims[][2] = {{320, 240}, {640, 480}};
    static const int mins[] = {16, 8};
    uint32_t rng = 0x51a7c3d1u;
    int checks = 0;
    for (int d = 0; d < 2; d++) {
        const int w = dims[d][0], h = dims[d][1];
        uint8_t *img = (uint8_t *)malloc((size_t)w * (size_t)h);
        assert(img != NULL);
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                rng = rng * 1664525u + 1013904223u;
                const int blk = (((x / 20) ^ (y / 20)) & 1) ? 210 : 35;
                const int noise = (int)((rng >> 26) & 31) - 16;
                int v = blk + noise;
                img[(size_t)y * (size_t)w + (size_t)x] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
            }
        napa_detector *ref_det = napa_create();
        napa_detector *par_det = napa_create();
        assert(ref_det != NULL && par_det != NULL);
        for (int mi = 0; mi < 2; mi++) {
            napa_params p = {mins[mi], 2, 10, NAPA_DEFAULT_MIN_BORDER_CELLS, 25, 0};
            napa_detection ref_out[32], par_out[32];
            const int ref_n = napa_detect(ref_det, img, w, h, w, &p, ref_out, 32);
            assert(ref_n >= 0);
            for (int th = 2; th <= 4; th += 2) {
                assert(napa_set_threads(par_det, th) == 0);
                for (int r = 0; r < 3; r++) {
                    const int par_n = napa_detect(par_det, img, w, h, w, &p, par_out, 32);
                    assert(par_n == ref_n);
                    if (ref_n > 0) assert(memcmp(ref_out, par_out, (size_t)ref_n * sizeof ref_out[0]) == 0);
                    checks++;
                }
            }
        }
        napa_destroy(ref_det);
        napa_destroy(par_det);
        free(img);
    }
    printf("%d forced-yield end-to-end multi-thread detections matched serial\n", checks);
}

int main(void) {
    static tally t;
    napa_mutex_init(&t.lock);
    long jobs = 0;
    for (int workers = 0; workers <= 7; workers++) {
        napa_pool *pool = workers ? pool_create(workers) : NULL;
        assert(workers == 0 || (pool != NULL && pool->workers == workers));
        assert(!pool_busy(pool));
        for (int round = 0; round < 300; round++) {
            int n = (round * 37) % 300;
            memset(t.hits, 0, sizeof t.hits);
            t.sum = 0, t.saw_idle = 0, t.pool = n > 1 ? pool : NULL;
            pool_run(pool, count, &t, n);
            assert(!pool_busy(pool) && t.saw_idle == 0);
            for (int i = 0; i < 512; i++) assert(t.hits[i] == (i < n));
            for (int i = 0; i < n; i++) assert(t.worker[i] >= 0 && t.worker[i] <= workers);
            assert(t.sum == (long long)n * (n - 1) / 2);
            jobs++;
        }
        pool_destroy(pool);
    }
    napa_detector *det = napa_create();
    assert(det != NULL && det->threads == 1 && det->pool == NULL);
    assert(napa_set_threads(det, 0) == -1 && napa_set_threads(det, NAPA_MAX_THREADS + 1) == -1);
    assert(napa_set_threads(NULL, 2) == -1);
    for (int k = 1; k <= NAPA_MAX_THREADS; k++) {
        assert(napa_set_threads(det, k) == 0);
        assert(det->threads == k && (k == 1 ? det->pool == NULL : det->pool->workers == k - 1));
        assert(det->worker_count == k - 1); /* one detector per pool thread, for decoding ahead */
        memset(t.hits, 0, sizeof t.hits);
        t.pool = det->pool, t.saw_idle = 0;
        pool_run(det->pool, count, &t, 64);
        assert(!pool_busy(det->pool) && t.saw_idle == 0);
        for (int i = 0; i < 64; i++) assert(t.hits[i] == 1);
    }
    assert(napa_set_threads(det, 3) == 0 && napa_set_threads(det, 3) == 0 && det->pool->workers == 2);
    napa_destroy(det); /* joins the workers */
    napa_mutex_destroy(&t.lock);
    assert(contended_runs() == 0);
    printf("%ld pool jobs at 1-8 threads, %d thread settings, 800 contended jobs passed\n", jobs, NAPA_MAX_THREADS);
    check_pool_caps_and_extend();
    check_bw_probe();
    check_banded_labels();
    check_partial_banded_labels();
    check_forced_yield_e2e();
    return 0;
}
