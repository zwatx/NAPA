/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
#ifndef NAPA_CORE_H
#define NAPA_CORE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define NAPA_API __declspec(dllexport)
#else
#define NAPA_API __attribute__((visibility("default")))
#endif

typedef struct napa_detector napa_detector;

#define NAPA_MAX_SIDE 30000
#define NAPA_MAX_THREADS 16

#define NAPA_BORDER_CELLS 28
#define NAPA_DEFAULT_MIN_BORDER_CELLS 22

typedef struct {
    int min_tag_px;       /* 8..NAPA_MAX_SIDE */
    int max_hamming;      /* 0..3, capped by family; at 3, tag36h11 also weighs near-threshold cells */
    int min_contrast;     /* 1..255 */
    int min_border_cells; /* 0..NAPA_BORDER_CELLS (28), scaled to family */
    int sharpening_x100;  /* 0..100 */
    int split_touching;   /* 0 off, 1 on, 2 auto; 1/2 also run board-lattice recovery (<=256 px, regular grid) */
} napa_params;

#define NAPA_SOFT_DECODED (-1) /* hamming sentinel from soft decode */

typedef struct {
    int id;
    int hamming;
    float decision_margin;
    double corners[8]; /* x0, y0, ... in OpenCV order, pixel-centre coords */
} napa_detection;

/* Bit k at (x[k], y[k]) MSB-first (set=white) from square top-left; 180-deg OpenCV orientation. */
typedef struct {
    int ncodes, nbits;
    int width;
    int total_width;
    int reversed;
    int min_distance;
    int max_hamming;
    int recommended_hamming;
    int8_t x[64], y[64];
} napa_family_layout;

NAPA_API int napa_params_size(void);

NAPA_API napa_detector *napa_create(void);
NAPA_API napa_detector *napa_create_family(const char *family);
NAPA_API int napa_family_count(void);
NAPA_API const char *napa_family_name(int index);
NAPA_API int napa_family_info(const char *family, napa_family_layout *info);
NAPA_API int napa_family_code(const char *family, int id, uint64_t *code);
NAPA_API void napa_destroy(napa_detector *det);

/* 8-bit gray, stride >= width, 1..NAPA_MAX_SIDE; out NULL iff max_out == 0; not thread-safe.
 * Returns detections written (<= max_out), -1 invalid args, or -2 OOM. */
NAPA_API int napa_detect(napa_detector *det, const uint8_t *img, int width, int height, int stride,
                         const napa_params *params, napa_detection *out, int max_out);
NAPA_API int napa_detect_shadows(napa_detector *det, const uint8_t *img, int width, int height, int stride,
                                 const napa_params *params, napa_detection *out, int max_out);
/* shadow_min_tag_px: 0 (full) or params->min_tag_px..NAPA_MAX_SIDE. */
NAPA_API int napa_detect_shadows_configured(napa_detector *det, const uint8_t *img, int width, int height,
                                           int stride, const napa_params *params, napa_detection *out,
                                           int max_out, int shadow_min_tag_px);

#define NAPA_OPTION_SOFT_DECODE 1u
#define NAPA_OPTION_ALIGN_CORNERS 2u
#define NAPA_OPTION_RECOVER_SMALL_TAGS 4u

/* tag36h11 only (-1 otherwise or on unknown options); recover_shadows: 0 or 1.
 * Below min_tag_px 16, a soft read may also refine corners of an unrefined ordinary read of the same ID. */
NAPA_API int napa_detect_soft(napa_detector *det, const uint8_t *img, int width, int height, int stride,
                              const napa_params *params, napa_detection *out, int max_out, int recover_shadows,
                              int shadow_min_tag_px);
NAPA_API int napa_detect_options(napa_detector *det, const uint8_t *img, int width, int height, int stride,
                                 const napa_params *params, napa_detection *out, int max_out, int recover_shadows,
                                 int shadow_min_tag_px, unsigned options);

/* gamma in [1, 4], tag36h11 only; returns 0 or -1. */
NAPA_API int napa_set_camera_gamma(napa_detector *det, double gamma);

#define NAPA_LENS_NONE 0
#define NAPA_LENS_BROWN_CONRADY 1
#define NAPA_LENS_FISHEYE 2
/* intrinsics: [fx, fy, cx, cy, skew]; BROWN_CONRADY: 4/5/8/12/14 coeffs (tau=0);
 * FISHEYE: 4; NONE: NULLs ok. Returns 0 or -1. */
NAPA_API int napa_set_lens(napa_detector *det, int model, const double *intrinsics, const double *coefficients,
                           int count);

#define NAPA_TAG_SHAPE_TALL 1
#define NAPA_TAG_SHAPE_WIDE 2
NAPA_API int napa_set_tag_shape(napa_detector *det, int shape);
NAPA_API int napa_set_fast_lens_guide(napa_detector *det, int on);
NAPA_API int napa_set_regrow_small_tags(napa_detector *det, int on);
/* tag36h11 only: 0 (default, unbounded) or NAPA_MIN_WORK_BUDGET..NAPA_MAX_WORK_BUDGET (128 recommended). 0 or -1. */
#define NAPA_MIN_WORK_BUDGET 16
#define NAPA_MAX_WORK_BUDGET 65535
NAPA_API int napa_set_work_budget(napa_detector *det, int failures);
/* Candidates skipped by work_budget on the last call, or -1 for NULL det. */
NAPA_API int napa_work_budget_cut(const napa_detector *det);
/* 1: full-resolution second look around unreadable 8-64 px blobs (min_tag_px 22-31 for tag36h11; appends only). 0 off. */
NAPA_API int napa_set_fine_search(napa_detector *det, int on);

/* colour!=0: BGR(3)/BGRA(4) to gray; else byte 0 of pixel_bytes (1..4). det may be NULL. Returns 0 or -1. */
NAPA_API int napa_gray_from_pixels(napa_detector *det, const uint8_t *src, int width, int height, int stride,
                                   int pixel_bytes, int colour, uint8_t *dst, int dst_stride);

/* 1..NAPA_MAX_THREADS; returns 0, -1 invalid, or -2 start failed. */
NAPA_API int napa_set_threads(napa_detector *det, int threads);

/* Returns 0 ok, 1 unmeasurable, -1 invalid; edge_cells may be NULL (NaN if unfitted). */
NAPA_API int napa_border_bias_cells(napa_detector *det, const uint8_t *img, int width, int height, int stride,
                                    const napa_params *params, const double corners[8], double *bias_cells,
                                    double *edge_cells);

/* id 0..586, 36 bits MSB-first (set=white), 180-deg OpenCV orientation; returns 0 or -1. */
NAPA_API int napa_tag36h11_code(int id, uint64_t *code);

#ifdef __cplusplus
}
#endif

#endif
