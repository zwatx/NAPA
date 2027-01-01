/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#undef near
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
#include <time.h>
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

#if defined(__linux__) && defined(__aarch64__)
#define NAPA_LINUX_AARCH64 1
#endif

typedef struct napa_pool {
    int workers;
    napa_thread_t thread[NAPA_MAX_THREADS];
    napa_mutex_t lock;
    napa_mutex_t owner;
    napa_cond_t work, park, done_cond, progress;
    void (*fn)(void *ctx, int index, int worker);
    void *ctx;
    struct napa_pool_worker { struct napa_pool *pool; int id; } arg[NAPA_MAX_THREADS];
    int jobs, next, done, stop, active_helpers;
#if defined(_WIN32)
    volatile LONG busy;
#else
    int busy;
#endif
    uint32_t parked_mask;
    uint64_t generation;
} napa_pool;

#if !defined(_WIN32) && (defined(__GNUC__) || defined(__clang__))
#define NAPA_ATOMIC_POOL 1
#endif
#if defined(NAPA_ATOMIC_POOL) && defined(NAPA_LINUX_AARCH64) && defined(__aarch64__)
#define NAPA_POOL_SPIN 1
#endif

static int pool_busy(const napa_pool *pool) {
#ifdef NAPA_ATOMIC_POOL
    return pool != NULL && __atomic_load_n(&pool->busy, __ATOMIC_RELAXED) != 0;
#elif defined(_WIN32)
    return pool != NULL && InterlockedCompareExchange(&((napa_pool *)pool)->busy, 0, 0) != 0;
#else
    if (pool == NULL) return 0;
    napa_mutex_lock(&((napa_pool *)pool)->lock);
    const int b = pool->busy;
    napa_mutex_unlock(&((napa_pool *)pool)->lock);
    return b != 0;
#endif
}

static uint64_t napa_mono_ns(void) {
#if defined(_WIN32)
    LARGE_INTEGER freq, now;
    if (!QueryPerformanceFrequency(&freq) || freq.QuadPart == 0) return 0;
    QueryPerformanceCounter(&now);
    return (uint64_t)(now.QuadPart / freq.QuadPart) * 1000000000ULL +
        (uint64_t)(now.QuadPart % freq.QuadPart) * 1000000000ULL / (uint64_t)freq.QuadPart;
#elif defined(CLOCK_MONOTONIC)
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0)
        return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
    return 0;
#else
    return 0;
#endif
}

#ifdef NAPA_ATOMIC_POOL
static int pool_claim(napa_pool *pool) {
    for (;;) {
        int index = __atomic_load_n(&pool->next, __ATOMIC_RELAXED);
        const int jobs = __atomic_load_n(&pool->jobs, __ATOMIC_ACQUIRE);
        if (index >= jobs) return -1;
        if (__atomic_compare_exchange_n(&pool->next, &index, index + 1, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) return index;
    }
}

/* Called and returns with lock held; batching done prevents pool_run from reusing ctx while workers still claim. */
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
    __atomic_store_n(&pool->done, pool->done + completed, __ATOMIC_RELEASE);
    if (pool->done == pool->jobs) napa_cond_broadcast(&pool->done_cond);
}
#else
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
    uint64_t seen = 0;
    napa_mutex_lock(&pool->lock);
    for (;;) {
        while (!pool->stop && (pool->generation == seen || id > pool->active_helpers)) {
            if (pool->active_helpers > 0 && id > pool->active_helpers) {
                pool->parked_mask |= 1u << id;
                napa_cond_wait(&pool->park, &pool->lock);
                pool->parked_mask &= ~(1u << id);
            } else {
                napa_cond_wait(&pool->work, &pool->lock);
            }
        }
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
    if (pool->parked_mask) napa_cond_broadcast(&pool->park);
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
    napa_cond_destroy(&pool->park);
    napa_cond_destroy(&pool->done_cond);
    napa_cond_destroy(&pool->progress);
    napa_mutex_destroy(&pool->lock);
    napa_mutex_destroy(&pool->owner);
    free(pool);
}

static napa_pool *pool_create(int workers) {
    napa_pool *pool = (napa_pool *)calloc(1, sizeof(napa_pool));
    if (pool == NULL) return NULL;
    int ready = 0;
    if (napa_mutex_init(&pool->lock) == 0) ready++;
    if (ready == 1 && napa_mutex_init(&pool->owner) == 0) ready++;
    if (ready == 2 && napa_cond_init(&pool->work) == 0) ready++;
    if (ready == 3 && napa_cond_init(&pool->park) == 0) ready++;
    if (ready == 4 && napa_cond_init(&pool->done_cond) == 0) ready++;
    if (ready == 5 && napa_cond_init(&pool->progress) == 0) ready++;
    if (ready < 6) {
        if (ready > 4) napa_cond_destroy(&pool->done_cond);
        if (ready > 3) napa_cond_destroy(&pool->park);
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
            pool_destroy(pool);
            return NULL;
        }
        pool->workers = i + 1;
    }
    return pool;
}

static void pool_wake_active(napa_pool *pool) {
    napa_cond_broadcast(&pool->work);
    const uint32_t need_mask = (2u << pool->active_helpers) - 1u;
    if (pool->parked_mask & need_mask) napa_cond_broadcast(&pool->park);
}

static void pool_run_max(napa_pool *pool, void (*fn)(void *, int, int), void *ctx, int n, int max_threads) {
    if (pool == NULL || n <= 1 || max_threads <= 1 || !napa_mutex_trylock(&pool->owner)) {
        for (int i = 0; i < n; i++) fn(ctx, i, 0);
        return;
    }
#ifdef NAPA_ATOMIC_POOL
    __atomic_store_n(&pool->busy, 1, __ATOMIC_RELAXED);
#elif defined(_WIN32)
    InterlockedExchange(&pool->busy, 1);
#endif
    napa_mutex_lock(&pool->lock);
#if !defined(NAPA_ATOMIC_POOL) && !defined(_WIN32)
    pool->busy = 1;
#endif
    int cap = max_threads - 1;
    if (cap > pool->workers) cap = pool->workers;
    pool->fn = fn, pool->ctx = ctx;
#ifdef NAPA_ATOMIC_POOL
    __atomic_store_n(&pool->jobs, n, __ATOMIC_RELEASE);
    __atomic_store_n(&pool->next, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&pool->done, 0, __ATOMIC_RELEASE);
#else
    pool->jobs = n, pool->next = 0, pool->done = 0;
#endif
    pool->active_helpers = cap;
    pool->generation++;
    pool_wake_active(pool);
    for (;;) {
        pool_drain(pool, 0);
        if (pool->done == pool->jobs) break;
#ifdef NAPA_POOL_SPIN
        const int jobs = pool->jobs;
        napa_mutex_unlock(&pool->lock);
        for (int i = 0; i < 512; i++) {
            if (__atomic_load_n(&pool->done, __ATOMIC_ACQUIRE) >= jobs ||
                __atomic_load_n(&pool->next, __ATOMIC_RELAXED) < __atomic_load_n(&pool->jobs, __ATOMIC_ACQUIRE)) break;
            __asm__ volatile("yield");
        }
        napa_mutex_lock(&pool->lock);
        if (pool->done == pool->jobs) break;
        if (__atomic_load_n(&pool->next, __ATOMIC_RELAXED) < pool->jobs) continue;
#endif
        while (pool->done < pool->jobs) {
#ifdef NAPA_ATOMIC_POOL
            if (__atomic_load_n(&pool->next, __ATOMIC_RELAXED) < pool->jobs) break;
#else
            if (pool->next < pool->jobs) break;
#endif
            napa_cond_wait(&pool->done_cond, &pool->lock);
        }
    }
    pool->active_helpers = 0;
#if !defined(NAPA_ATOMIC_POOL) && !defined(_WIN32)
    pool->busy = 0;
#endif
    napa_mutex_unlock(&pool->lock);
#ifdef NAPA_ATOMIC_POOL
    __atomic_store_n(&pool->busy, 0, __ATOMIC_RELAXED);
#elif defined(_WIN32)
    InterlockedExchange(&pool->busy, 0);
#endif
    napa_mutex_unlock(&pool->owner);
}

static int pool_others_done(const napa_pool *pool) {
#ifdef NAPA_ATOMIC_POOL
    if (pool == NULL) return 0;
    const int jobs = __atomic_load_n(&pool->jobs, __ATOMIC_ACQUIRE);
    return jobs > 1 && __atomic_load_n(&pool->done, __ATOMIC_ACQUIRE) >= jobs - 1;
#else
    if (pool == NULL) return 0;
    napa_mutex_lock(&((napa_pool *)pool)->lock);
    const int done = pool->jobs > 1 && pool->done >= pool->jobs - 1;
    napa_mutex_unlock(&((napa_pool *)pool)->lock);
    return done;
#endif
}

static void pool_run(napa_pool *pool, void (*fn)(void *, int, int), void *ctx, int n) {
    pool_run_max(pool, fn, ctx, n, NAPA_MAX_THREADS);
}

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

/* Only safe for flags set by lower indices of the same job; waiting on higher indices can deadlock. */
static void pool_await_timed(napa_pool *pool, const int *flags, int from, int to, uint64_t *wait_ns) {
    if (pool == NULL) return;
    napa_mutex_lock(&pool->lock);
    uint64_t t0 = 0;
    for (int i = from; i < to; i++)
        while (!flags[i]) {
            if (wait_ns && !t0) t0 = napa_mono_ns();
            napa_cond_wait(&pool->progress, &pool->lock);
        }
    if (t0) *wait_ns += napa_mono_ns() - t0;
    napa_mutex_unlock(&pool->lock);
}

static void pool_await(napa_pool *pool, const int *flags, int from, int to) {
    pool_await_timed(pool, flags, from, to, NULL);
}

static int pool_extend(napa_pool *pool, const void *ctx, int n) {
    if (pool == NULL) return 0;
    napa_mutex_lock(&pool->lock);
    const int on_pool = pool->ctx == ctx && pool->done < pool->jobs;
    if (on_pool) {
#ifdef NAPA_ATOMIC_POOL
        __atomic_store_n(&pool->jobs, pool->jobs + n, __ATOMIC_RELEASE);
#else
        pool->jobs += n;
#endif
        /* Bump generation and wake only helpers allowed by active_helpers. */
        pool->generation++;
        pool_wake_active(pool);
        napa_cond_broadcast(&pool->done_cond);
    }
    napa_mutex_unlock(&pool->lock);
    return on_pool;
}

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
