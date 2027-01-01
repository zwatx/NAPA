/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Napa core: plain C ABI for the sparse-sampling AprilTag detector. */
#ifndef NAPA_CORE_H
#define NAPA_CORE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#if defined(NAPA_STATIC)
#define NAPA_API
#elif defined(NAPA_BUILDING_CORE)
#define NAPA_API __declspec(dllexport)
#elif defined(NAPA_SHARED)
#define NAPA_API __declspec(dllimport)
#else
#define NAPA_API
#endif
#else
#define NAPA_API __attribute__((visibility("default")))
#endif

typedef struct napa_detector napa_detector;

#define NAPA_MAX_SIDE 30000 /* the largest image width or height accepted */
#define NAPA_MAX_THREADS 16 /* the most threads napa_set_threads accepts */

/* napa_params.min_border_cells counts dark border cells out of tag36h11's 28, whatever the family. */
#define NAPA_BORDER_CELLS 28
#define NAPA_DEFAULT_MIN_BORDER_CELLS 22 /* the Python wrapper's default */

typedef struct {
    int min_tag_px;       /* smallest black-square side to guarantee, in pixels (8-30000) */
    int max_hamming;      /* corrected payload bits (0-3), capped by the family (napa_family_layout). Families
                           * with close codes correct bits past their safe limit only if they are the least
                           * certain readings. 0: exact codes only */
    int min_contrast;     /* grey levels between tag black and the white quiet zone (1-255) */
    int min_border_cells; /* dark border cells required out of NAPA_BORDER_CELLS (0-28), scaled to the family's
                           * own border */
    int sharpening_x100;  /* cell sharpening strength x100 (0-100); upstream AprilTag uses 25 */
    int split_touching;   /* 1: also decode dark shapes that touch others only at a corner, as tags do in
                           * AprilGrid boards and checkerboards; slower. 2: only on frames where a decoded tag
                           * touches dark shapes at its corners, detecting those again with 1. 0: off */
} napa_params;
/* With split_touching 1 or 2, board-lattice recovery reads missing tags up to 256 pixels on a regular grid of at
 * least three reads; with 0 and min_tag_px under 16, it runs up to 24 pixels (eight-cell families, no tag shape or
 * camera gamma). */

/* napa_detection.hamming of a tag read as a whole picture (napa_detect_soft): no bits were counted. */
#define NAPA_SOFT_DECODED (-1)

typedef struct {
    int id;              /* the tag's ID in the detector's family */
    int hamming;         /* payload bits corrected, or NAPA_SOFT_DECODED from napa_detect_soft */
    float decision_margin; /* min of white and black payload bits' mean distance from the threshold */
    double corners[8]; /* x0, y0, ... in OpenCV corner order, pixel-centre coordinates */
} napa_detection;

/* A tag family's layout, for drawing its tags (napa_family_info). Cell (x[k], y[k]) holds bit k of a
 * code, most significant first, in cells from the detected square's top-left cell (negative, or at least
 * `width`, outside it). As napa_tag36h11_code, the layout is the official artwork turned 180 degrees. */
typedef struct {
    int ncodes, nbits;
    int width;        /* cells across the detected square, whose side is the tag size */
    int total_width;  /* cells across the printed tag */
    int reversed;     /* the square prints white inside a black frame (tagStandard, tagCircle, tagCustom) */
    int min_distance; /* minimum Hamming distance between codes */
    int max_hamming;  /* the most payload bits napa_params.max_hamming may correct: larger values are capped */
    int recommended_hamming; /* a default for max_hamming: bits corrected outright while chance matches stay at
                              * most 1e-4 per candidate, or, for families with close codes, the most bits the
                              * least-certain correction may fix */
    int8_t x[64], y[64];
} napa_family_layout;

/* Size of the napa_params layout this library reads. Callers must use a matching header. */
NAPA_API int napa_params_size(void);

/* A detector for tag36h11, the default family. */
NAPA_API napa_detector *napa_create(void);
/* A detector for one family by name ("tag36h11", "tag16h5", "tag25h9", "tag36h10", "tagStandard41h12",
 * "tagStandard52h13", "tagCircle21h7", "tagCircle49h12", "tagCustom48h12"). NULL if the name is unknown
 * or memory runs out. */
NAPA_API napa_detector *napa_create_family(const char *family);
NAPA_API int napa_family_count(void);
NAPA_API const char *napa_family_name(int index); /* NULL outside 0 .. napa_family_count() - 1 */
NAPA_API int napa_family_info(const char *family, napa_family_layout *info); /* 0, or -1 if unknown */
/* Code `id` of a family, bits as napa_family_layout describes, a set bit for a white cell. 0 or -1. */
NAPA_API int napa_family_code(const char *family, int id, uint64_t *code);
NAPA_API void napa_destroy(napa_detector *det);
/* Detect the detector's family of tags in an 8-bit grayscale image of width x height pixels, with stride bytes
 * per row (at least width). Each side is 1 to NAPA_MAX_SIDE pixels; an image under 16 pixels on either side holds
 * no tag and returns 0. Returns the number of detections written, at most max_out: a return equal to max_out can
 * mean that more tags were found and dropped, so pass a larger buffer. Returns -1 on invalid input or parameters
 * (see napa_params for ranges), or -2 if allocation fails, which leaves the contents of out unspecified. max_out
 * must be nonnegative; out may be NULL only when max_out is zero. A detector handle is not thread-safe; use one
 * per thread or camera stream.
 * Unless napa_set_camera_gamma gives a curve, blurred tag36h11 tags are fitted again in linear light under a gamma
 * estimated from each tag, and a tag36h11, tag36h10 or tag25h9 tag that decodes but cannot be refined is tried once
 * more at gamma 2.2; the corners of a tag read that way can be several pixels off. With or without it, a tag36h11 tag
 * under a long streak is fitted again with a wider window. Both re-fits are kept only where the tag matches the view
 * better; the wider one is compared before any gamma correction. */
NAPA_API int napa_detect(napa_detector *det, const uint8_t *img, int width, int height, int stride,
                         const napa_params *params, napa_detection *out, int max_out);
/* Experimental shadow recovery: ordinary napa_detect results first, then exact-code detections
 * from a lower proposal threshold, up to max_out. Original corners are unchanged. Same arguments and
 * returns as napa_detect. No extra search for families whose exact-code chance-match rate exceeds the
 * split recovery budget. */
NAPA_API int napa_detect_shadows(napa_detector *det, const uint8_t *img, int width, int height, int stride,
                                 const napa_params *params, napa_detection *out, int max_out);
/* Recovery sampling minimum: 0 preserves full sensitivity; otherwise params->min_tag_px through
 * 30000 inclusive. Larger values trade sensitivity for speed. Ordinary outputs are unchanged.
 * Invalid settings return -1, including at zero capacity. */
NAPA_API int napa_detect_shadows_configured(napa_detector *det, const uint8_t *img, int width, int height,
                                           int stride, const napa_params *params, napa_detection *out,
                                           int max_out, int shadow_min_tag_px);
/* Options for napa_detect_options. */
#define NAPA_OPTION_SOFT_DECODE 1u
#define NAPA_OPTION_ALIGN_CORNERS 2u
#define NAPA_OPTION_RECOVER_SMALL_TAGS 4u
#define NAPA_OPTION_FIT_TAG_EDGES 8u

/* Experimental, tag36h11 only (-1 otherwise). The ordinary results of napa_detect, or of
 * napa_detect_shadows_configured when recover_shadows is 1, then tiny tags (sides of about 8-19 pixels) recognised
 * by comparing the whole tag with every code, and tags with a flat patch over part of the payload. Those carry
 * hamming NAPA_SOFT_DECODED; they are not exact matches and structured non-tags can pass. A soft read may also lend its
 * corners to an ordinary read of the same ID left unrefined below min_tag_px 16 or recovered from a board lattice. The
 * first call on a detector builds about 700 KB of tables. */
NAPA_API int napa_detect_soft(napa_detector *det, const uint8_t *img, int width, int height, int stride,
                              const napa_params *params, napa_detection *out, int max_out, int recover_shadows,
                              int shadow_min_tag_px);
/* As napa_detect_soft with any of the NAPA_OPTION flags. NAPA_OPTION_ALIGN_CORNERS re-aligns blurred tags' corners
 * after decoding. NAPA_OPTION_RECOVER_SMALL_TAGS appends guarded reads from the ordinary scan's undersized fits when
 * max_hamming is at least two. NAPA_OPTION_FIT_TAG_EDGES re-fits each decoded tag36h11 tag's corners to all its outer
 * and interior edges, with blur and shift estimates per tag axis and one clipped-white estimate, or to its whole picture
 * when its cells are small, its edges wide or its white margin cluttered, provided it was not read as curved (both in
 * the lens' undistorted plane when one is set). It keeps the ordinary corners when no fit passes its checks.
 * Experimental, tag36h11 only (-1 otherwise); -1 for unknown flags. */
NAPA_API int napa_detect_options(napa_detector *det, const uint8_t *img, int width, int height, int stride,
                                 const napa_params *params, napa_detection *out, int max_out, int recover_shadows,
                                 int shadow_min_tag_px, unsigned options);
/* How well the corners of the last napa_detect_options call's first max_out detections are known, in its order: the
 * standard deviation of a corner coordinate, px, for a pose solver that weighs tags. For a tag that
 * NAPA_OPTION_FIT_TAG_EDGES re-fitted, it follows from the noise the fit's residuals show and how far the tag's lines
 * lie from the fit; the others get a typical 0.2. Errors a whole tag shares are not in it: the lens model, a tag that is
 * not flat. Returns how many were written,
 * 0 when that call did not have the option or failed; -1 on invalid arguments. */
NAPA_API int napa_corner_noise(const napa_detector *det, double *out, int max_out);
/* The camera's tone curve, as a gamma from 1 (the default: estimated per blurred tag) to 4. Experimental, tag36h11 only
 * (-1 otherwise). Corners are then refined on a linearized copy of each tag. Applies to every later call on this
 * detector. A wrong value is worse than none on a linear camera. */
NAPA_API int napa_set_camera_gamma(napa_detector *det, double gamma);
/* The camera's lens, from its calibration, in OpenCV's conventions (pixel centres at integers). Sides are then
 * fitted as straight lines through the lens instead of in pixels, and corners mapped back to pixels; the image is
 * never remapped. intrinsics: fx, fy, cx, cy, skew (K[0][1]; only the fisheye model uses it, as fx * alpha, like
 * OpenCV). NAPA_LENS_BROWN_CONRADY takes OpenCV's distortion coefficients (k1, k2, p1, p2[, k3[, k4, k5, k6[, s1,
 * s2, s3, s4[, tau_x, tau_y]]]]): count 4, 5, 8, 12 or 14, tau values 0. NAPA_LENS_FISHEYE takes cv::fisheye's
 * k1-k4: count 4. NAPA_LENS_NONE (the default) clears it; intrinsics and coefficients may then be NULL. Applies to
 * every later call on this detector. 0, or -1 for invalid input. */
#define NAPA_LENS_NONE 0
#define NAPA_LENS_BROWN_CONRADY 1
#define NAPA_LENS_FISHEYE 2
NAPA_API int napa_set_lens(napa_detector *det, int model, const double *intrinsics, const double *coefficients,
                           int count);
/* How tags look in the frame, for the ordinary pass's sampling: 0 (the default) samples alike both ways. TALL
 * samples half as many rows, for tags turned about the vertical axis, which look narrow and tall; WIDE half as many
 * columns, for a camera on its side. The sampling across the narrow side is unchanged; fitting and decoding read
 * the frame at full resolution. Meant for a min_tag_px that samples every pixel or every other one (up to 31 for
 * tag36h11); the Python wrapper refuses a shape above that. Applies to every later call on this detector. 0, or -1
 * for an unknown shape. */
#define NAPA_TAG_SHAPE_TALL 1
#define NAPA_TAG_SHAPE_WIDE 2
NAPA_API int napa_set_tag_shape(napa_detector *det, int shape);
/* 1: on frames of at least two megapixels sampled every other pixel, with no tag shape, the ordinary pass searches
 * only a rectangle around contrast found on a sparse grid (every eighth column of every sixteenth row), so tags
 * between those samples can be missed. 0 (the default) searches the whole frame. Applies to every later call on this
 * detector. 0, or -1 for another value. */
NAPA_API int napa_set_fast_lens_guide(napa_detector *det, int on);
/* 1: a small candidate (up to about 28 pixels) at the finest level that doesn't fit or read is regrown at full
 * resolution and tried again in the same pass, at most 32 per pass. It finds small tags whose thin border comes apart
 * when sampled every other pixel, for a few percent more time. 0 (the default) doesn't. Applies to every later call on
 * this detector. 0, or -1 for another value. */
NAPA_API int napa_set_regrow_small_tags(napa_detector *det, int on);
/* Nonzero budgets are tag36h11 only; 0 (the default) leaves the search unbounded on any family.
 * NAPA_MIN_WORK_BUDGET to NAPA_MAX_WORK_BUDGET (128 recommended) bounds a cluttered frame's time: each search level
 * tries its most tag-like candidates first and stops after that many failed fits and decodes since its last decoded
 * tag, with 16 more for each decoded tag. A level where fewer than 128 candidates pass the quick screens is tried in
 * full, and so is a later candidate whose rough payload is close to a codeword. Applies to every later call on this
 * detector. 0, or -1 for another value or family. */
#define NAPA_MIN_WORK_BUDGET 16
#define NAPA_MAX_WORK_BUDGET 65535
NAPA_API int napa_set_work_budget(napa_detector *det, int failures);
/* The candidates the last detection call left untried under the work budget: 0 when its results are those of an
 * unbounded call. -1 for a NULL detector. */
NAPA_API int napa_work_budget_cut(const napa_detector *det);
/* 1: after every other pass, look again at full resolution around blobs of 8 to 64 pixels the every-other-pixel
 * search could not read, and append what reads; earlier results are unchanged. It needs a min_tag_px that samples
 * every other pixel (22 to 31 for tag36h11) and does nothing for tag16h5 and tagCircle21h7 or on a frame the fast
 * lens guide crops. 0 (the default) doesn't. Applies to every later call on this detector. 0, or -1 for another
 * value. */
NAPA_API int napa_set_fine_search(napa_detector *det, int on);
/* An 8-bit greyscale copy of interleaved pixels, for napa_detect: colour 1 converts BGR (pixel_bytes 3) or BGRA (4)
 * with OpenCV's BGR2GRAY weights, giving exactly cv2.cvtColor's values. Colour 0 copies byte 0 of each pixel_bytes-byte
 * pixel (1-4), such as the luma of YUYV frames (pixel_bytes 2). stride and dst_stride are bytes per row. det, if not
 * NULL, lends its threads (napa_set_threads) to large frames. 0, or -1 on invalid arguments. */
NAPA_API int napa_gray_from_pixels(napa_detector *det, const uint8_t *src, int width, int height, int stride,
                                   int pixel_bytes, int colour, uint8_t *dst, int dst_stride);
/* Threads one detection call may use, 1 (the default) to 16: the calling thread plus threads - 1 workers this
 * detector owns. Results are identical at every count; only latency changes. With several cameras already filling
 * the cores, leave it at 1. Applies to every later call on this detector. 0, -1 for an invalid count, or -2 if the
 * threads or their per-thread state can't be allocated (the previous setting stays). */
NAPA_API int napa_set_threads(napa_detector *det, int threads);
/* A tag's mean border-width bias, in cells, at the given corners: positive when the black border reads narrow.
 * Samples raw pixels in frame coordinates without gamma linearization. If edge_cells is
 * not NULL it receives the width of the blurred outer edges in cells, or NaN if they could not be fitted.
 * 0 on success; 1 if nothing could be measured or -1 on invalid input, both leaving bias_cells and edge_cells as they
 * were. Width/height must be 2 to NAPA_MAX_SIDE, stride at least width, corners finite, and parameters within napa_params
 * ranges. */
NAPA_API int napa_border_bias_cells(napa_detector *det, const uint8_t *img, int width, int height, int stride,
                                    const napa_params *params, const double corners[8], double *bias_cells,
                                    double *edge_cells);
/* The payload of tag36h11 tag `id` (0-586): the 6x6 cells inside the black border, row-major, most
 * significant of the 36 bits first, a set bit for a white cell. The grid is in OpenCV's orientation, which
 * is the official artwork turned 180 degrees: its first bit is the official tag's bottom-right payload
 * cell. Returns 0, or -1 for an invalid id or a NULL code. */
NAPA_API int napa_tag36h11_code(int id, uint64_t *code);

/* The pose arithmetic of the Python package, which these serve: they may change between releases. None of them keeps
 * state or allocates. Poses are row-major 4x4 rigid transforms; covariances are row-major 6x6, translation first, then a
 * small rotation applied on the left, both in the pose's outer frame. camera is fx, fy, cx, cy and OpenCV's 14 distortion
 * coefficients, pixels are x, y pairs and points x, y, z triples. The routines return -1 for rejected pointer, count
 * or option arguments. They do not validate all numeric inputs. Supply a valid camera and finite model parameters.
 * An unsolved or undefined result is reported as described for each routine below.
 *
 * Both poses of each of count square tags seen at four corners each, in OpenCV's SOLVEPNP_IPPE_SQUARE order, the one with
 * the lower error first. out receives NAPA_POSE_SQUARE numbers a tag: each pose's rotation vector and translation (12), their
 * RMS corner errors in pixels (2), how many of the two are in front of the camera (1), the first one's distance (1) and both as
 * transforms (32). That count is 0 when the tag has no pose or the better one's error is over max_error, and what a missing
 * pose has is 0. Returns 0 after processing the batch, including batches with no solved poses. */
#define NAPA_POSE_SQUARE 48
NAPA_API int napa_pose_squares(const double *pixels, int count, double size, const double *camera, double max_error,
                               double *out);
/* The camera's two poses in the field from a tag's own two, each a rotation vector and a translation as above, and the tag's
 * pose there. Both transforms are in WPILib's axes. Returns 1, 0 when a pose is not finite or has a corner behind the
 * camera, or -2 when the result is not finite. */
NAPA_API int napa_pose_from_tag(const double *vectors, double size, const double *field_from_tag, double *field_from_camera);
/* The camera's pose from several tags, whose corners are points in the order above, in the field with its axes turned to
 * OpenCV's. Solved for when solve is set, and otherwise given in out. out receives 33 + tags numbers: the points' pose in the
 * camera (16), the camera's in the field in WPILib's axes (16), the tags' mean distance from it (1) and each tag's mean squared
 * corner error in px^2, infinite with a corner behind the camera. Returns 1, or 0 when no pose has every corner in front
 * or a given one, its points or pixels are not finite. */
NAPA_API int napa_pose_camera(const double *points, const double *pixels, int tags, const double *camera, int solve,
                              double *out);
/* The covariances of count tags' poses, two per tag of which solutions are set, for noise px of corner noise. Each of a
 * tag's poses also covers the other, by its likelihood: weights and covariances receive both parts and summaries the whole.
 * solutions receives how many have a covariance. With inverse set, poses are the camera's in the points' frame, else the
 * points' in the camera's. axes turns the camera's axes into OpenCV's, or is NULL. Returns 0 after processing the
 * batch, including batches with no defined covariances, or -2 if a mixture is not finite. */
NAPA_API int napa_pose_pairs(const double *poses, int *solutions, int count, int inverse, const double *axes,
                             const double *points, const double *pixels, int point_count, const double *camera,
                             double noise, double tempering, double slack, double *covariances, double *weights,
                             double *summaries);
/* The covariance of one pose, start, of the points in the camera's frame, following the error toward its mirror unless that
 * is NULL: steps, 0 first and at most 16, are shares of the way there, each solved again in up to rounds rounds. poses,
 * covariances and weights receive a part per step kept, summary the whole; with inverse set, all are of the camera in the
 * points' frame. Returns the number of parts, 0 if the covariance is undefined or -2 if it overflowed. */
NAPA_API int napa_pose_path(const double *start, const double *mirror, int inverse, const double *axes,
                            const double *points, const double *pixels, int point_count, const double *camera,
                            double noise, double tempering, double slack, double skip_sigmas, double skip_cost,
                            const double *steps, int step_count, int rounds, double *poses, double *covariances,
                            double *weights, double *summary);
/* The mirrored pose of count points near one plane, 4 or more: of the two that fit them flattened onto it, the one turned
 * farther from pose, in OpenCV's camera axes. Returns 1, or 0 when neither fits or the points are not near a plane. */
NAPA_API int napa_pose_mirror(const double *pose, const double *points, const double *pixels, int count,
                              const double *camera, double *mirror);
/* The viewing angles of count tags' corners from the optical axis, right and down, in radians: 10 numbers a tag, x and y of
 * each corner and then of their mean. And from those corner angles the 2x2 covariance of the mean ones, NaN without
 * one. Both return 0 after processing the batch. Covariances accept finite non-negative noise, including zero. */
NAPA_API int napa_tag_angles(const double *pixels, int count, const double *camera, double *out);
NAPA_API int napa_tag_angle_covariances(const double *angles, int count, const double *camera, double noise, double *out);

#ifdef __cplusplus
}
#endif

#endif
