/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Fuzz target for the C core: every public detection entry point on frames built from the input, and the pose functions on
 * numbers from it.
 *
 * Built with clang and libFuzzer (-DNAPA_LIBFUZZER), or as a self-contained random driver with any C compiler:
 * `./napa_fuzz 2000` runs 2000 random inputs, `./napa_fuzz FILE...` replays inputs such as libFuzzer crash
 * reproducers. CI's native-sanitizers job (.github/workflows/ci.yml) has the exact build flags.
 *
 * The first bytes choose the frame size, stride, family, parameters, entry point and how many real tag
 * codes to draw; the rest is texture. Frames are allocated at exactly stride * height bytes, so a sanitizer
 * reports any read past the caller's buffer. Every result is checked against the API contract. */
#include "../../src/napa_vision/_native/napa_core.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_OUT 80
/* 1: fine search on, at a min_tag_px whose base stride is 2, so every input reaches its second look. */
#ifndef NAPA_FUZZ_FINE
#define NAPA_FUZZ_FINE 0
#endif

static long detections_seen; /* reported by the random driver: the drawn tags must reach decoding */
static long threaded_comparisons, nonempty_comparisons, pose_parts, mirrors, cameras;
static uint64_t output_hash = 14695981039346656037ull;

static void hash_bytes(const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < n; i++) output_hash = (output_hash ^ b[i]) * 1099511628211ull;
}

static void hash_detections(int n, const napa_detection *out) {
    hash_bytes(&n, sizeof n);
    for (int i = 0; i < n; i++) {
        hash_bytes(&out[i].id, sizeof out[i].id);
        hash_bytes(&out[i].hamming, sizeof out[i].hamming);
        hash_bytes(&out[i].decision_margin, sizeof out[i].decision_margin);
        hash_bytes(out[i].corners, sizeof out[i].corners);
    }
}

static uint8_t byte_at(const uint8_t *data, size_t size, size_t i) { return size ? data[i % size] : (uint8_t)(i * 37); }

/* Draw a family code as a tag: border, payload and quiet ring, `cell` pixels per cell, with a per-row shear. */
static void draw_tag(uint8_t *img, int w, int h, int stride, const napa_family_layout *L, uint64_t code, int x0, int y0,
                     int cell, int shear, uint8_t dark, uint8_t light) {
    const int total = L->total_width, pad = (total - L->width) / 2;
    for (int cy = 0; cy < total; cy++)
        for (int cx = 0; cx < total; cx++) {
            int sx = cx - pad, sy = cy - pad; /* cells from the detected square's top-left */
            int in_sq = sx >= 0 && sy >= 0 && sx < L->width && sy < L->width;
            int border = in_sq && (sx == 0 || sy == 0 || sx == L->width - 1 || sy == L->width - 1);
            int frame = !in_sq && sx >= -1 && sy >= -1 && sx <= L->width && sy <= L->width;
            int is_data = 0, bit = 0;
            for (int k = 0; k < L->nbits; k++)
                if (L->x[k] == sx && L->y[k] == sy) {
                    is_data = 1, bit = (int)((code >> (L->nbits - 1 - k)) & 1);
                    break;
                }
            int white = is_data ? bit : (L->reversed ? (border || !frame) : !border);
            for (int py = 0; py < cell; py++)
                for (int px = 0; px < cell; px++) {
                    int y = y0 + cy * cell + py, x = x0 + cx * cell + px + (shear * (cy * cell + py)) / 16;
                    if (x >= 0 && y >= 0 && x < w && y < h) img[(size_t)y * stride + x] = white ? light : dark;
                }
        }
}

static void check(int ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "napa_fuzz: contract violated: %s\n", what);
        abort();
    }
}

static void configure(napa_detector *det, const char *family, const uint8_t *data, size_t size,
                      int w, int h, int shape, int threads) {
    check(napa_set_tag_shape(det, shape) == 0, "tag shape");
    if (data[17] & 1) {
        int status = napa_set_camera_gamma(det, 1.0 + (data[18] % 31) / 10.0);
        check(status == (strcmp(family, "tag36h11") == 0 ? 0 : -1), "gamma family contract");
    }
    check(napa_set_regrow_small_tags(det, (data[20] >> 3) & 1) == 0, "regrow small tags");
    check(napa_set_fast_lens_guide(det, NAPA_FUZZ_FINE ? 0 : ((data[20] >> 4) & 1)) == 0, "fast lens guide");
    if (data[20] & 32)
        check(napa_set_work_budget(det, NAPA_MIN_WORK_BUDGET) == (strcmp(family, "tag36h11") == 0 ? 0 : -1),
              "work budget family contract");
    check(napa_set_fine_search(det, NAPA_FUZZ_FINE || ((data[20] >> 6) & 1)) == 0, "fine search");
    check(napa_set_threads(det, threads) == 0, "threads");
    if (data[23] % 3) { /* a lens model, mild to extreme, centred anywhere */
        const double f = 0.4 * w + 4.0 * (byte_at(data, size, 24) % 200);
        const double intrinsics[5] = {f, f * (0.9 + (byte_at(data, size, 25) % 21) / 100.0),
                                      (byte_at(data, size, 26) / 255.0) * w, (byte_at(data, size, 27) / 255.0) * h, 0};
        double k[8];
        for (int i = 0; i < 8; i++) k[i] = ((int)byte_at(data, size, 28 + i) - 128) / (i < 2 ? 160.0 : 900.0);
        const int fisheye = data[23] % 3 == 2;
        int status = napa_set_lens(det, fisheye ? NAPA_LENS_FISHEYE : NAPA_LENS_BROWN_CONRADY,
                                   intrinsics, k, fisheye ? 4 : 8);
        check(status == 0 || status == -1, "lens status");
    }
}

static int detect(napa_detector *det, const uint8_t *img, int w, int h, int stride, const napa_params *p,
                  napa_detection *out, int max_out, int mode, const uint8_t *data, size_t size) {
    switch (mode) {
    case 0: return napa_detect(det, img, w, h, stride, p, out, max_out);
    case 1: return napa_detect_shadows(det, img, w, h, stride, p, out, max_out);
    case 2: return napa_detect_shadows_configured(det, img, w, h, stride, p, out, max_out,
                                                data[19] % 2 ? 0 : p->min_tag_px + data[19] % 64);
    case 3: return napa_detect_soft(det, img, w, h, stride, p, out, max_out, data[19] & 1, 0);
    case 4: return napa_detect_options(det, img, w, h, stride, p, out, max_out, data[19] & 1, 0,
                                       data[20] % 8 | (data[19] & 2 ? NAPA_OPTION_FIT_TAG_EDGES : 0));
    default: {
        double corners[8], bias = 0, edge = 0;
        for (int k = 0; k < 8; k++) corners[k] = (double)byte_at(data, size, 21 + k) * (k & 1 ? h : w) / 255.0;
        if (data[21] & 1) {
            for (int k = 0; k < 8; k++) corners[k] = (corners[k] - 0.5 * (k & 1 ? h : w)) * 1e6;
        }
        int status = napa_border_bias_cells(det, img, w, h, stride, p, corners, &bias, &edge);
        check(status >= -1 && status <= 1, "border bias status");
        if (status == 0) check(isfinite(bias) && (isnan(edge) || isfinite(edge)), "finite border bias");
        return 0;
    }
    }
}

/* Reads correct at most max_hamming bits, capped by the family. */
static int hamming_limit(const napa_family_layout *L, int max_hamming) {
    return max_hamming < L->max_hamming ? max_hamming : L->max_hamming;
}

static void validate(int n, const napa_detection *out, int max_out, int ncodes, int limit, int mode, int is_36h11,
                     int soft_allowed) {
    check(n >= -2 && n <= max_out, "detection count within -2..max_out");
    if ((mode == 3 || mode == 4) && !is_36h11) {
        check(n == -1, "non-tag36h11 must fail tag36h11-only entry point");
        return;
    }
    check(n != -1, "valid parameters rejected");
    for (int i = 0; i < n; i++) {
        check(out[i].id >= 0 && out[i].id < ncodes, "id in family");
        const int hamming = out[i].hamming;
        check((soft_allowed && hamming == NAPA_SOFT_DECODED) || (hamming >= 0 && hamming <= limit), "hamming range");
        check(isfinite(out[i].decision_margin), "finite margin");
        for (int k = 0; k < 8; k++) check(isfinite(out[i].corners[k]), "finite corners");
    }
}

static void compare(int n, const napa_detection *out, int nr, const napa_detection *reference, int threads) {
    /* Independent allocations may fail under different memory pressure. Successful calls must agree. */
    if (n == -2 || nr == -2) return;
    check(n == nr, "threaded count matches single-thread count");
    for (int i = 0; i < n; i++) {
        check(out[i].id == reference[i].id, "threaded ID order");
        check(out[i].hamming == reference[i].hamming, "threaded hamming");
        check(memcmp(&out[i].decision_margin, &reference[i].decision_margin, sizeof out[i].decision_margin) == 0,
              "threaded margin");
        for (int k = 0; k < 8; k++)
            check(memcmp(&out[i].corners[k], &reference[i].corners[k], sizeof out[i].corners[k]) == 0, "threaded corner");
    }
    if (threads > 1 && n >= 0) {
        threaded_comparisons++;
        if (n > 0) nonempty_comparisons++;
    }
}

/* The corner noise of the detectors' last n and nr detections: one each after tag edge fits, else none. */
static void compare_noise(const napa_detector *det, int n, const napa_detector *reference, int nr, int fitted) {
    double got[MAX_OUT], expected[MAX_OUT];
    const int m = napa_corner_noise(det, got, MAX_OUT), mr = napa_corner_noise(reference, expected, MAX_OUT);
    check(m == (fitted && n > 0 ? n : 0) && mr == (fitted && nr > 0 ? nr : 0), "one corner noise per detection");
    for (int i = 0; i < m; i++) check(isfinite(got[i]) && got[i] > 0, "finite corner noise");
    if (m == mr) check(memcmp(got, expected, (size_t)m * sizeof *got) == 0, "threaded corner noise");
    hash_bytes(got, (size_t)m * sizeof *got);
}

/* Frame size multiplier. Above 1, every input also uses threads and may have a smooth, quiet texture, so CI's
 * ThreadSanitizer run reaches what only large frames thread (NAPA_THREAD_MIN_SAMPLES): banded labelling on coarser
 * levels and, on a quiet frame, the finest level's rows raked alongside its threshold bands. */
#ifndef NAPA_FUZZ_SCALE
#define NAPA_FUZZ_SCALE 1
#endif
static long large_threaded; /* inputs at least that large, with threads */

static void hash_doubles(const double *v, size_t n) {
    for (size_t i = 0; i < n; i++) {
        const double x = isnan(v[i]) ? 0.5 : v[i]; /* a NaN's sign and payload are not part of the contract */
        hash_bytes(&x, sizeof x);
    }
}

/* count doubles at their exact size: ordinary ones near `about`, with a few extreme or not finite. */
static double *pose_doubles(const uint8_t *data, size_t size, size_t *at, int count, const double *about, double spread) {
    static const double odd[8] = {NAN, INFINITY, -INFINITY, 1e300, -1e200, 1e-310, 0, -1};
    double *v = (double *)malloc((size_t)count * sizeof *v);
    check(v != NULL, "pose alloc");
    for (int i = 0; i < count; i++, *at += 2) {
        const int a = byte_at(data, size, *at), b = byte_at(data, size, *at + 1);
        v[i] = a == 255 ? odd[b % 8] : (about != NULL ? about[i] : 0) + spread * ((a * 256 + b) / 32768. - 1);
    }
    return v;
}

static void fuzz_poses(const uint8_t *data, size_t size) {
    static const double camera_about[18] = {900, 900, 640, 400}, unit[32] = {1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, 2, 0, 0, 0, 1,
                                                                            1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, 2, 0, 0, 0, 1};
    static const double axes_about[9] = {0, -1, 0, 0, 0, -1, 1, 0, 0}, steps[7] = {0, -.25, .25, .5, .75, 1, 1.25};
    const int count = byte_at(data, size, 3) % 4, points = byte_at(data, size, 5) % 9, inverse = byte_at(data, size, 7) & 1;
    const double noise = byte_at(data, size, 9) == 0 ? 1e200 : .01 * byte_at(data, size, 9);
    size_t at = 11;
    double poses_about[3 * 32];
    for (int i = 0; i < 3 * 32; i++) poses_about[i] = unit[i % 32];
    double *camera = pose_doubles(data, size, &at, 18, camera_about, byte_at(data, size, 1) % 3 * .05);
    double *corners = pose_doubles(data, size, &at, 8 * count, NULL, 600);
    double *poses = pose_doubles(data, size, &at, 32 * count, poses_about, .3);
    double *start = pose_doubles(data, size, &at, 16, unit, .3), *mirror = pose_doubles(data, size, &at, 16, unit, .6);
    double *object = pose_doubles(data, size, &at, 3 * points, NULL, .5);
    double *pixels = pose_doubles(data, size, &at, 2 * points * (count > 0 ? count : 1), NULL, 600);
    double *axes = byte_at(data, size, 7) & 2 ? pose_doubles(data, size, &at, 9, axes_about, 0) : NULL;
    double *found = (double *)malloc(NAPA_POSE_SQUARE * sizeof(double) * (size_t)count);
    double *angles = (double *)malloc(10 * sizeof(double) * (size_t)count), *fit = (double *)malloc(35 * sizeof(double));
    double *covariances = (double *)malloc(72 * sizeof(double) * 4), *weights = (double *)malloc(8 * sizeof(double));
    double *summaries = (double *)malloc(72 * sizeof(double) * 4), *path = (double *)malloc(7 * 16 * sizeof(double));
    int defined[4];
    check(covariances != NULL && weights != NULL && summaries != NULL && path != NULL, "pose output alloc");
    check(napa_pose_squares(corners, count, .1651, camera, inverse ? 5 : INFINITY, found) == 0, "pose squares");
    for (int i = 0; i < count; i++) {
        const double *tag = found + NAPA_POSE_SQUARE * i, solutions = tag[14];
        check(solutions == 0 || solutions == 1 || solutions == 2, "pose solutions");
        for (int k = 0; k < NAPA_POSE_SQUARE; k++) check(isfinite(tag[k]), "pose finite");
        for (int k = 0; k < solutions; k++) check(tag[6 * k + 5] > 0, "pose in front");
        if (solutions == 2) check(tag[12] <= tag[13], "pose order");
        defined[i] = byte_at(data, size, 13 + (size_t)i) % 3;
        const int seen = napa_pose_from_tag(tag, .1651, start, path);
        check(seen == 1 || seen == 0 || seen == -2, "pose from tag");
        for (int k = 0; k < 32 && seen == 1; k++) check(isfinite(path[k]), "pose from tag finite");
        hash_bytes(&seen, sizeof seen);
        if (seen == 1) hash_doubles(path, 32);
    }
    hash_doubles(found, NAPA_POSE_SQUARE * (size_t)count);
    check(napa_tag_angles(corners, count, camera, angles) == 0, "tag angles");
    hash_doubles(angles, 10 * (size_t)count);
    for (int i = 0; i < count; i++) memmove(angles + 8 * i, angles + 10 * i, 8 * sizeof(double));
    check(napa_tag_angle_covariances(angles, count, camera, noise, covariances) == 0, "tag angle covariances");
    hash_doubles(covariances, 4 * (size_t)count);
    int status = napa_pose_pairs(poses, defined, count, inverse, axes, object, pixels, points, camera, noise, 2, .1,
                                 covariances, weights, summaries);
    check(status == 0 || status == -2, "pose pairs");
    for (int i = 0; i < count && status == 0; i++)
        for (int k = 0; k < 36 * defined[i]; k++) check(isfinite(summaries[72 * i + k]), "pose pair covariance");
    hash_bytes(&status, sizeof status);
    status = napa_pose_path(start, byte_at(data, size, 15) & 1 ? mirror : NULL, inverse, axes, object, pixels, points, camera, noise,
                            1, .1, byte_at(data, size, 15) & 2 ? INFINITY : 30, 100, steps, 7, 3, path, covariances, weights, summaries);
    check(status == -2 || (status >= 0 && status <= 7), "pose path");
    if (status > 0) hash_doubles(path, 16 * (size_t)status), hash_doubles(summaries, 36);
    hash_bytes(&status, sizeof status);
    pose_parts += status > 1;
    if (points >= 4) {
        status = napa_pose_mirror(start, object, pixels, points, camera, path);
        check(status == 0 || status == 1, "pose mirror");
        for (int k = 0; k < 16 * status; k++) check(isfinite(path[k]), "pose mirror finite");
        hash_bytes(&status, sizeof status), hash_doubles(path, 16 * (size_t)status);
        mirrors += status;
    }
    int finite = 1;
    for (int k = 0; k < 16; k++) finite = finite && isfinite(start[k]);
    for (int k = 0; k < points / 4 * 12; k++) finite = finite && isfinite(object[k]);
    for (int k = 0; k < points / 4 * 8; k++) finite = finite && isfinite(pixels[k]);
    for (int solve = 0; solve < 2 && points >= 4; solve++) {
        memcpy(fit, start, 16 * sizeof(double));
        status = napa_pose_camera(object, pixels, points / 4, camera, solve, fit);
        check(solve ? status == 0 || status == 1 : status == finite, "pose camera");
        for (int k = 0; k < 16 && status; k++) check(isfinite(fit[k]), "pose camera finite");
        hash_bytes(&status, sizeof status);
        if (status) hash_doubles(fit, 33 + (size_t)points / 4);
        cameras += solve && status;
    }
    free(path), free(summaries), free(weights), free(covariances), free(fit), free(angles), free(found), free(axes), free(pixels);
    free(object), free(mirror), free(start), free(poses), free(corners), free(camera);
}

static int fuzz_one(const uint8_t *data, size_t size) {
    fuzz_poses(data, size);
    if (size < 24) return 0;
    const int w = 16 + NAPA_FUZZ_SCALE * ((data[0] | (data[1] & 3) << 8) % 640);
    const int h = 16 + NAPA_FUZZ_SCALE * ((data[2] | (data[3] & 1) << 8) % 400);
    const int stride = w + data[4] % 9;
    int family = data[5] % napa_family_count();
    if (NAPA_FUZZ_FINE) {
        const char *cand = napa_family_name(family);
        if (strcmp(cand, "tag16h5") == 0 || strcmp(cand, "tagCircle21h7") == 0) family = 0;
    }
    napa_params p;
    p.min_tag_px = NAPA_FUZZ_SCALE > 1 ? 22 + data[6] % 24 : 8 + data[6] % 72; /* scaled: finest strides 2-4 */
    p.max_hamming = data[7] % 4;
    p.min_contrast = 1 + data[8] % 120;
    p.min_border_cells = data[9] % 29;
    p.sharpening_x100 = data[10] % 101;
    p.split_touching = data[11] % 3;
    const int mode = data[12] % 6, ntags = data[13] % 7, max_out = data[14] % MAX_OUT;
    const int shape = NAPA_FUZZ_FINE ? 0 : data[15] % 3, texture = NAPA_FUZZ_SCALE > 1 && data[16] & 1 ? 4 : data[16] % 4;

    uint8_t *img = (uint8_t *)malloc((size_t)stride * h); /* exact size: no padding to hide overreads */
    if (img == NULL) return 0;
    for (int y = 0; y < h; y++)
        for (int x = 0; x < stride; x++) {
            size_t i = 24 + (size_t)y * stride + x;
            uint8_t v = byte_at(data, size, i);
            img[(size_t)y * stride + x] = texture == 0 ? v : texture == 1 ? (uint8_t)(200 + (v & 31)) :
                                          texture == 2 ? (uint8_t)(((x / 7 + y / 5) & 1) ? 230 : 25) :
                                          texture == 3 ? (uint8_t)(v & 0xf0) : (uint8_t)(96 + (x + y) / 64 % 64 + (v & 1));
        }
    const char *name = napa_family_name(family);
    napa_family_layout L;
    check(napa_family_info(name, &L) == 0, "family info");
    if (NAPA_FUZZ_FINE) p.min_tag_px = (8 * L.width + 2) / 3 + data[6] % 4;
    for (int t = 0; t < ntags; t++) {
        uint64_t code = 0;
        int id = (byte_at(data, size, 17 + t) | byte_at(data, size, 18 + t) << 8) % L.ncodes;
        check(napa_family_code(name, id, &code) == 0, "family code");
        int cell = 1 + byte_at(data, size, 19 + t) % 9;
        int x0 = byte_at(data, size, 20 + 3 * t) % w - cell, y0 = byte_at(data, size, 21 + 3 * t) % h - cell;
        int shear = (int)(byte_at(data, size, 22 + t) % 17) - 8;
        uint8_t dark = byte_at(data, size, 23 + t) & 63, light = (uint8_t)(255 - (byte_at(data, size, 24 + t) & 63));
        draw_tag(img, w, h, stride, &L, code, x0, y0, cell, shear, dark, light);
    }

    napa_detector *det = napa_create_family(name), *reference = napa_create_family(name);
    if (det == NULL || reference == NULL) {
        napa_destroy(det);
        napa_destroy(reference);
        free(img);
        return 0;
    }
    const int threads = NAPA_FUZZ_SCALE > 1 ? 2 + data[22] % 5 : data[21] & 1 ? 1 + data[22] % 6 : 1;
    if (threads > 1 && (size_t)(w / 2) * (h / 2) >= 96 * 1024) large_threaded++;
    configure(det, name, data, size, w, h, shape, threads);
    configure(reference, name, data, size, w, h, shape, 1);
    napa_detection out[MAX_OUT], expected[MAX_OUT];
    const int limit = hamming_limit(&L, p.max_hamming);
    const int is_36h11 = strcmp(name, "tag36h11") == 0;
    const unsigned opts = (unsigned)(data[20] % 8) | (data[19] & 2 ? NAPA_OPTION_FIT_TAG_EDGES : 0u);
    const int soft_allowed = is_36h11 && (mode == 3 || (mode == 4 && (opts & NAPA_OPTION_SOFT_DECODE) != 0));
    for (int round = 0; round < 3; round++) { /* repeat calls reuse grown buffers and same-size split replay */
        int n = detect(det, img, w, h, stride, &p, out, max_out, mode, data, size);
        int nr = detect(reference, img, w, h, stride, &p, expected, max_out, mode, data, size);
        validate(n, out, max_out, L.ncodes, limit, mode, is_36h11, soft_allowed);
        validate(nr, expected, max_out, L.ncodes, limit, mode, is_36h11, soft_allowed);
        compare(n, out, nr, expected, threads);
        if (mode == 4) compare_noise(det, n, reference, nr, (opts & NAPA_OPTION_FIT_TAG_EDGES) != 0);
        check(napa_work_budget_cut(det) == napa_work_budget_cut(reference), "threaded work budget cut");
        hash_detections(n, out);
        if (n > 0) detections_seen += n;
        if (round == 0 && w > 32 && h > 32) { /* then a smaller frame: buffers must not assume the larger size */
            napa_detection small[4], expected_small[4];
            int m = napa_detect(det, img, w / 2, h / 2, stride, &p, small, 4);
            int mr = napa_detect(reference, img, w / 2, h / 2, stride, &p, expected_small, 4);
            validate(m, small, 4, L.ncodes, limit, 0, is_36h11, 0);
            validate(mr, expected_small, 4, L.ncodes, limit, 0, is_36h11, 0);
            compare(m, small, mr, expected_small, threads);
        }
    }
    if (data[20] & 2) { /* the colour conversion: a BGR copy of the frame must convert back to OpenCV's grey */
        const int pixel = 3 + (data[20] & 4 ? 1 : 0), cstride = w * pixel + data[4] % 5;
        uint8_t *colour = (uint8_t *)malloc((size_t)cstride * h), *grey = (uint8_t *)malloc((size_t)w * h);
        if (colour != NULL && grey != NULL) {
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                    for (int c = 0; c < pixel; c++) colour[(size_t)y * cstride + x * pixel + c] = byte_at(data, size, 24 + (size_t)(y * w + x) * 3 + c);
            check(napa_gray_from_pixels(det, colour, w, h, cstride, pixel, 1, grey, w) == 0, "colour conversion");
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++) {
                    const uint8_t *q = colour + (size_t)y * cstride + x * pixel;
                    check(grey[(size_t)y * w + x] == (uint8_t)((q[0] * 3735u + q[1] * 19235u + q[2] * 9798u + 16384u) >> 15), "grey value");
                }
            check(napa_gray_from_pixels(det, colour, w, h, cstride, pixel, 0, grey, w) == 0, "plane copy");
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++) check(grey[(size_t)y * w + x] == colour[(size_t)y * cstride + x * pixel], "plane value");
        }
        free(colour);
        free(grey);
    }
    napa_destroy(det);
    napa_destroy(reference);
    free(img);
    return 0;
}

#ifdef NAPA_LIBFUZZER
int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) { return fuzz_one(data, size); }
#else
static uint32_t rng = 20261112u;
static uint8_t next_byte(void) {
    rng = rng * 1664525u + 1013904223u;
    return (uint8_t)(rng >> 24);
}

static void check_deterministic_cases(void) {
    {
        uint64_t c0 = 0, c1 = 0;
        check(napa_tag36h11_code(0, &c0) == 0 && napa_family_code("tag36h11", 0, &c1) == 0 && c0 == c1, "tag36h11 code 0");
        check(napa_tag36h11_code(586, &c0) == 0 && napa_family_code("tag36h11", 586, &c1) == 0 && c0 == c1, "tag36h11 code 586");
        check(napa_tag36h11_code(-1, &c0) == -1 && napa_tag36h11_code(587, &c0) == -1 && napa_tag36h11_code(0, NULL) == -1,
              "tag36h11 invalid");
    }
    /* Deterministic non-empty threaded comparison for every family (including outer-payload families). */
    for (int f = 0; f < napa_family_count(); f++) {
        const char *name = napa_family_name(f);
        napa_family_layout L;
        uint64_t code = 0;
        check(napa_family_info(name, &L) == 0, "det family info");
        check(napa_family_code(name, 0, &code) == 0, "det family code");
        const int cell = 8, w = 240, h = 240;
        uint8_t *img = (uint8_t *)malloc((size_t)w * h);
        check(img != NULL, "det alloc");
        memset(img, 240, (size_t)w * h);
        draw_tag(img, w, h, w, &L, code, 40, 40, cell, 0, 15, 240);
        napa_detector *det = napa_create_family(name), *ref = napa_create_family(name);
        check(det != NULL && ref != NULL, "det create");
        check(napa_set_threads(det, 4) == 0 && napa_set_threads(ref, 1) == 0, "det threads");
        napa_params p = {22, L.recommended_hamming, 20, 22, 25, 2};
        napa_detection out[8], exp[8];
        int n = napa_detect(det, img, w, h, w, &p, out, 8);
        int nr = napa_detect(ref, img, w, h, w, &p, exp, 8);
        check(n == 1 && out[0].id == 0 && out[0].hamming == 0, "det family tag found");
        compare(n, out, nr, exp, 4);
        hash_detections(n, out);
        napa_destroy(det);
        napa_destroy(ref);
        free(img);
    }
    /* Narrow tall frame crossing the 48k ARM64-Linux banded threshold (exercised on x86 via -DNAPA_LINUX_AARCH64=1). */
    {
        const int w = 16, h = 30000;
        uint8_t *img = (uint8_t *)malloc((size_t)w * h);
        check(img != NULL, "narrow alloc");
        for (int y = 0; y < h; y++) memset(img + (size_t)y * w, (y & 1) ? 0 : 255, (size_t)w);
        napa_detector *det = napa_create(), *ref = napa_create();
        check(det != NULL && ref != NULL, "narrow create");
        check(napa_set_threads(det, 4) == 0 && napa_set_threads(ref, 1) == 0, "narrow threads");
        napa_params p = {32, 3, 20, 22, 25, 2};
        napa_detection out[4], exp[4];
        int n = napa_detect(det, img, w, h, w, &p, out, 4);
        int nr = napa_detect(ref, img, w, h, w, &p, exp, 4);
        check(n == 0, "narrow empty");
        compare(n, out, nr, exp, 4);
        napa_destroy(det);
        napa_destroy(ref);
        free(img);
    }
    for (int blurred = 0; blurred < 2; blurred++) {
        const int w = 360, h = 240;
        napa_family_layout L;
        uint64_t code0 = 0, code1 = 0;
        check(napa_family_info("tag36h11", &L) == 0 && napa_family_code("tag36h11", 5, &code0) == 0 &&
                  napa_family_code("tag36h11", 7, &code1) == 0,
              "fit family");
        uint8_t *img = (uint8_t *)malloc((size_t)w * h), *line = (uint8_t *)malloc((size_t)w);
        check(img != NULL && line != NULL, "fit alloc");
        memset(img, 240, (size_t)w * h);
        draw_tag(img, w, h, w, &L, code0, 32, 40, blurred ? 12 : 8, 0, 15, 240);
        draw_tag(img, w, h, w, &L, code1, 200, 40, blurred ? 12 : 8, 0, 15, 240);
        for (int pass = 0; blurred && pass < 6; pass++) {
            const int rows = pass % 2 ? w : h, len = pass % 2 ? h : w;
            const int along = pass % 2 ? w : 1, across = pass % 2 ? 1 : w;
            for (int r = 0; r < rows; r++) {
                uint8_t *px = img + (size_t)r * across;
                for (int i = 0; i < len; i++) {
                    int sum = 0;
                    for (int j = i - 4; j <= i + 4; j++) sum += px[(j < 0 ? 0 : j >= len ? len - 1 : j) * along];
                    line[i] = (uint8_t)((sum + 4) / 9);
                }
                for (int i = 0; i < len; i++) px[i * along] = line[i];
            }
        }
        napa_detector *det = napa_create(), *ref = napa_create();
        check(det != NULL && ref != NULL, "fit create");
        check(napa_set_threads(det, 4) == 0 && napa_set_threads(ref, 1) == 0, "fit threads");
        napa_params p = {22, 3, 20, 22, 25, 2};
        napa_detection out[4], exp[4], off[4];
        int n = napa_detect_options(det, img, w, h, w, &p, out, 4, 0, 0, NAPA_OPTION_FIT_TAG_EDGES);
        int nr = napa_detect_options(ref, img, w, h, w, &p, exp, 4, 0, 0, NAPA_OPTION_FIT_TAG_EDGES);
        compare_noise(det, n, ref, nr, 1);
        int no = napa_detect(ref, img, w, h, w, &p, off, 4);
        compare(n, out, nr, exp, 4);
        hash_detections(n, out);
        check(n == 2 && no == 2, "fit keeps both reads");
        for (int k = 0; k < 2; k++) {
            check(out[k].id == off[k].id && out[k].hamming == off[k].hamming, "fit keeps the read");
            check(memcmp(out[k].corners, off[k].corners, sizeof off[k].corners) != 0, "fit kept");
        }
        napa_destroy(det);
        napa_destroy(ref);
        free(line);
        free(img);
    }
}

int main(int argc, char **argv) {
    if (argc > 1 && argv[1][0] >= '0' && argv[1][0] <= '9') {
        check_deterministic_cases();
        long iterations = strtol(argv[1], NULL, 10);
        for (long it = 0; it < iterations; it++) {
            /* Every fourth input is a short one (24-39 bytes). Each is allocated at its exact size, so AddressSanitizer
             * catches a read past the input as libFuzzer's exactly sized inputs would. */
            size_t size = it % 4 == 0 ? 24 + (size_t)(it / 4 % 16) : 24 + (size_t)next_byte() * 16;
            uint8_t *buf = (uint8_t *)malloc(size);
            if (buf == NULL) return 2;
            for (size_t i = 0; i < size; i++) buf[i] = next_byte();
            fuzz_one(buf, size);
            free(buf);
        }
        printf("%ld random fuzz inputs passed, %ld detections, %ld threaded comparisons (%ld non-empty), "
               "%ld large threaded, %ld mirrors, %ld mirror paths, %ld cameras, hash %016llx\n", iterations, detections_seen, threaded_comparisons,
               nonempty_comparisons, large_threaded, mirrors, pose_parts, cameras, (unsigned long long)output_hash);
        return 0;
    }
    for (int a = 1; a < argc; a++) { /* replay files, e.g. libFuzzer crash reproducers */
        FILE *f = fopen(argv[a], "rb");
        if (f == NULL) return 2;
        static uint8_t buf[1 << 20];
        size_t size = fread(buf, 1, sizeof buf, f);
        fclose(f);
        fuzz_one(buf, size);
    }
    printf("%d fuzz input files passed\n", argc - 1);
    return 0;
}
#endif
