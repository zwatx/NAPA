/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Part of napa_core.c's single translation unit, included there and not compiled on its own:
 * the worker pool behind napa_set_threads, and napa_popcount64. */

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

/* Sampling and dispatch tuned for Linux on AArch64 (the Pi). CI also defines it on x86 to run the scalar parts of
 * those paths, so code that needs the CPU itself also tests __aarch64__. */
#if defined(__linux__) && defined(__aarch64__)
#define NAPA_LINUX_AARCH64 1
#endif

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
#if defined(NAPA_ATOMIC_POOL) && defined(NAPA_LINUX_AARCH64) && defined(__aarch64__)
#define NAPA_POOL_SPIN 1 /* pool_run spins on done before sleeping; pool_drain publishes done with release */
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
#ifdef NAPA_POOL_SPIN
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
#ifdef NAPA_POOL_SPIN
    /* On the Pi the caller usually finishes just before the last worker reports: spin up to 512 yields before
     * sleeping on done_cond. */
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
