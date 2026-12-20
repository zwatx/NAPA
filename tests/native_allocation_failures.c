/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Fail one allocation in a named processing stage, or every allocation over a size cap, without changing the
 * normal implementation. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static const char *fail_stage;
static int fail_calloc, fail_hits;

void napa_test_fail_allocation(const char *stage, int zeroed) {
    fail_stage = stage;
    fail_calloc = zeroed;
    fail_hits = 0;
}
int napa_test_allocation_hits(void) { return fail_hits; }

static size_t cap_bytes, largest_request;

void napa_test_cap_allocation(size_t bytes) {
    cap_bytes = bytes;
    largest_request = 0;
}
size_t napa_test_largest_allocation(void) { return largest_request; }

static int over_cap(size_t bytes) {
    if (cap_bytes == 0) return 0;
    if (bytes > largest_request) largest_request = bytes;
    return bytes > cap_bytes;
}

static int fail_here(const char *stage, int zeroed) {
    if (fail_stage && zeroed == fail_calloc && strcmp(stage, fail_stage) == 0) {
        fail_hits++;
        return 1;
    }
    return 0;
}
static void *stage_malloc(size_t bytes, const char *stage) {
    return fail_here(stage, 0) || over_cap(bytes) ? NULL : malloc(bytes);
}
static void *stage_calloc(size_t count, size_t bytes, const char *stage) {
    size_t total = bytes != 0 && count > SIZE_MAX / bytes ? SIZE_MAX : count * bytes;
    return fail_here(stage, 1) || over_cap(total) ? NULL : calloc(count, bytes);
}
static void *stage_realloc(void *p, size_t bytes, const char *stage) {
    return fail_here(stage, 0) || over_cap(bytes) ? NULL : realloc(p, bytes);
}
#define malloc(bytes) stage_malloc(bytes, __func__)
#define calloc(count, bytes) stage_calloc(count, bytes, __func__)
#define realloc(p, bytes) stage_realloc(p, bytes, __func__)
#include "../src/napa_vision/_native/napa_core.c"
#undef malloc
#undef calloc
#undef realloc
