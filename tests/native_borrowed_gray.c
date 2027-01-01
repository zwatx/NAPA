/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Public detection on exact-size read-only inputs must match padded owned input.
 * Vertical contrast forces the final threshold bands through their word loads. */
#ifdef NDEBUG
#error "Assertions required"
#endif
#define _GNU_SOURCE
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif
#define HAVE_GUARD_PAGES 1
#endif
#include "../src/napa_vision/_native/napa_core.c"

/* An exact-size read-only buffer of `bytes`, followed by a guard page where the platform has one. */
static uint8_t *guarded(size_t bytes, uint8_t **allocation, size_t *span) {
#ifdef HAVE_GUARD_PAGES
    long page = sysconf(_SC_PAGESIZE);
    assert(page > 0);
    *span = (bytes + (size_t)page - 1) / (size_t)page * (size_t)page;
    *allocation = mmap(NULL, *span + (size_t)page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(*allocation != MAP_FAILED);
    return *allocation + *span - bytes;
#else
    *span = bytes;
    *allocation = malloc(bytes);
    assert(*allocation);
    return *allocation;
#endif
}

static void protect(uint8_t *allocation, size_t span) {
#ifdef HAVE_GUARD_PAGES
    assert(mprotect(allocation, span, PROT_READ) == 0);
    assert(mprotect(allocation + span, (size_t)sysconf(_SC_PAGESIZE), PROT_NONE) == 0);
#else
    (void)allocation, (void)span;
#endif
}

static void release(uint8_t *allocation, size_t span) {
#ifdef HAVE_GUARD_PAGES
    assert(munmap(allocation, span + (size_t)sysconf(_SC_PAGESIZE)) == 0);
#else
    (void)span;
    free(allocation);
#endif
}

static int pitched_cases(napa_detector *detector, int *found) {
    const int widths[] = {16, 17, 63, 64, 65, 191, 193, 320}, pads[] = {1, 7, 64};
    napa_family_layout L;
    uint64_t code;
    assert(napa_family_info("tag36h11", &L) == 0 && napa_family_code("tag36h11", 5, &code) == 0);
    uint32_t r = 12345;
    int cases = 0;
    for (size_t i = 0; i < sizeof widths / sizeof widths[0]; i++) for (size_t j = 0; j < sizeof pads / sizeof pads[0]; j++) {
        const int w = widths[i], h = w >= 128 ? 131 : 23, stride = w + pads[j];
        uint8_t *packed = malloc((size_t)w * h), *allocation;
        assert(packed);
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            r = r * 1664525u + 1013904223u;
            packed[(size_t)y * w + x] = (uint8_t)((x < w / 2 ? 30 : 200) + (r >> 29));
        }
        if (w >= 128) /* tag36h11 id 5, 9 px cells, its quiet ring inside the frame */
            for (int cy = 0; cy < L.total_width; cy++) for (int cx = 0; cx < L.total_width; cx++) {
                const int sx = cx - (L.total_width - L.width) / 2, sy = cy - (L.total_width - L.width) / 2;
                const int border = sx >= 0 && sy >= 0 && sx < L.width && sy < L.width &&
                                   (sx == 0 || sy == 0 || sx == L.width - 1 || sy == L.width - 1);
                int white = !border;
                for (int k = 0; k < L.nbits; k++)
                    if (L.x[k] == sx && L.y[k] == sy) white = (int)((code >> (L.nbits - 1 - k)) & 1);
                for (int py = 0; py < 9; py++) for (int px = 0; px < 9; px++)
                    packed[(size_t)(10 + cy * 9 + py) * w + (size_t)(w - 120 + cx * 9 + px)] = white ? 235 : 15;
            }
        size_t span, bytes = (size_t)(h - 1) * stride + (size_t)w;
        uint8_t *input = guarded(bytes, &allocation, &span);
        for (size_t k = 0; k < bytes; k++) r = r * 1664525u + 1013904223u, input[k] = (uint8_t)(r >> 24);
        for (int y = 0; y < h; y++) memcpy(input + (size_t)y * stride, packed + (size_t)y * w, (size_t)w);
        protect(allocation, span);
        for (int minimum = 8; minimum <= 32; minimum *= 2) for (int split = 0; split <= 1; split++) {
            napa_params params = {minimum, 0, 10, 20, 25, split};
            napa_detection a[16], b[16];
            const int n = napa_detect(detector, packed, w, h, w, &params, a, 16);
            assert(n >= 0 && napa_detect(detector, input, w, h, stride, &params, b, 16) == n);
            for (int k = 0; k < n; k++) {
                assert(a[k].id == b[k].id && a[k].hamming == b[k].hamming);
                assert(memcmp(&a[k].decision_margin, &b[k].decision_margin, sizeof a[k].decision_margin) == 0);
                assert(memcmp(a[k].corners, b[k].corners, sizeof a[k].corners) == 0);
            }
            *found += n;
            cases++;
        }
        release(allocation, span);
        free(packed);
    }
    return cases;
}

static int odd_width_fused_cases(void) {
    /* Odd widths 32*k - 1 give lw = (w + 1) / 2 > w / 2 on stride-2 fused levels; exact-size guard pages catch
     * any 1-byte over-read past the end of the last row on both tight and padded strides, at 1 and 4 threads. */
    const int widths[] = {63, 95, 127, 191, 255, 319, 447, 639, 1023, 1439};
    const int heights[] = {97, 273};
    const int mins[] = {8, 15, 22};
    napa_detector *serial = napa_create(), *threaded = napa_create();
    assert(serial && threaded && napa_set_threads(threaded, 4) == 0);
    int cases = 0;
    for (size_t wi = 0; wi < sizeof widths / sizeof widths[0]; wi++)
        for (size_t hi = 0; hi < sizeof heights / sizeof heights[0]; hi++)
            for (int pad = 0; pad <= 1; pad++) {
                const int w = widths[wi], h = heights[hi], stride = w + pad * 5;
                const size_t bytes = (size_t)(h - 1) * (size_t)stride + (size_t)w;
                uint8_t *allocation;
                size_t span;
                uint8_t *input = guarded(bytes, &allocation, &span);
                for (size_t i = 0; i < bytes; i++)
                    input[i] = (uint8_t)((((i % (size_t)stride) / 12) ^ ((i / (size_t)stride) / 12)) & 1 ? 220 : 20);
                protect(allocation, span);
                for (size_t mi = 0; mi < sizeof mins / sizeof mins[0]; mi++) {
                    napa_params params = {mins[mi], 2, 20, NAPA_DEFAULT_MIN_BORDER_CELLS, 25, 0};
                    napa_detection a[32], b[32];
                    const int na = napa_detect(serial, input, w, h, stride, &params, a, 32);
                    const int nb = napa_detect(threaded, input, w, h, stride, &params, b, 32);
                    assert(na >= 0 && na == nb);
                    for (int k = 0; k < na; k++) {
                        assert(a[k].id == b[k].id && a[k].hamming == b[k].hamming);
                        assert(memcmp(a[k].corners, b[k].corners, sizeof a[k].corners) == 0);
                    }
                    cases++;
                }
                release(allocation, span);
            }
    napa_destroy(threaded);
    napa_destroy(serial);
    return cases;
}

int main(void) {
    const int widths[] = {16, 17, 21, 31, 33, 63, 64, 65, 191, 192, 193, 30000};
    napa_detector *detector = napa_create_family("tag36h11");
    assert(detector);
    int cases = 0, guards = 0;
    for (size_t i = 0; i < sizeof widths / sizeof widths[0]; i++) {
        int w = widths[i], h = 19, stride = w + 19;
        size_t bytes = (size_t)w * h;
        uint8_t *input, *allocation;
#ifdef HAVE_GUARD_PAGES
        long page = sysconf(_SC_PAGESIZE);
        assert(page > 0);
        size_t span = (bytes + (size_t)page - 1) / (size_t)page * (size_t)page;
        allocation = mmap(NULL, span + (size_t)page, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        assert(allocation != MAP_FAILED);
        input = allocation + span - bytes;
#else
        allocation = malloc(bytes);
        assert(allocation);
        input = allocation;
#endif
        uint8_t *padded = malloc((size_t)stride * h), *saved = malloc(bytes);
        assert(padded && saved);
        memset(padded, 177, (size_t)stride * h);
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            uint8_t value = x < w / 2 ? 20 : 230;
            input[(size_t)y * w + x] = value;
            padded[(size_t)y * stride + x] = value;
        }
        memcpy(saved, input, bytes);
#ifdef HAVE_GUARD_PAGES
        assert(mprotect(allocation, span, PROT_READ) == 0);
        assert(mprotect(allocation + span, (size_t)page, PROT_NONE) == 0);
        guards++;
#endif
        for (int minimum = 16; minimum <= 32; minimum *= 2) for (int split = 0; split <= 1; split++) {
            napa_params params = {minimum, 0, 10, 20, 25, split};
            napa_detection output[16];
            assert(napa_detect(detector, input, w, h, w, &params, output, 16) == 0);
            assert(napa_detect(detector, padded, w, h, stride, &params, output, 16) == 0);
            assert(memcmp(input, saved, bytes) == 0);
            cases++;
        }
        free(saved);
        free(padded);
#ifdef HAVE_GUARD_PAGES
        assert(munmap(allocation, span + (size_t)page) == 0);
#else
        free(allocation);
#endif
    }
    int found = 0;
    const int pitched = pitched_cases(detector, &found);
    assert(found > 0);
    napa_destroy(detector);
    const int odd_fused = odd_width_fused_cases();
    printf("{\"status\":\"PASS\",\"cases\":%d,\"guarded_inputs\":%d,\"pitched_cases\":%d,\"pitched_found\":%d,\"odd_fused_cases\":%d}\n",
           cases, guards, pitched, found, odd_fused);
    return 0;
}
