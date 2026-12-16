/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */

#define NAPA_HALF_CAP 6
#if NAPA_HALF_CAP != 6
#error "the SIMD half-tile caps compute 6/16 of the range as three rounded averages"
#endif

#define NAPA_FINEST_CONTRAST_NUM 12
#define NAPA_FINEST_CONTRAST_DEN 5
/* Finest-level multiplier on underexposed frames (at most NAPA_DIM_BRIGHT of an NAPA_DIM_GRID square grid of
 * samples above NAPA_DIM_LEVEL), whose tags can have only 36-47 grey levels of contrast. */
#define NAPA_DIM_CONTRAST_NUM 9
#define NAPA_DIM_GRID 16
#define NAPA_DIM_LEVEL 72
#define NAPA_DIM_BRIGHT 1
#define NAPA_SMALL_CELL_PX 1.8
#define NAPA_COMPACT_TAG_PX 16
static inline int compact_search(const napa_params *p) { return p->min_tag_px < NAPA_COMPACT_TAG_PX; }
#define NAPA_CURVED_TAG_MIN 0.3

#define NAPA_LOCAL_EDGE_SAMPLES 32
#define NAPA_LOCAL_EDGE_CONTRAST 20.0
#define NAPA_LOCAL_EDGE_RADIUS 3.0
#define NAPA_LOCAL_EDGE_DISAGREE 0.2
#define NAPA_LOCAL_MIN_MOVE 0.2
#define NAPA_LOCAL_BIAS_MIN 0.25
#define NAPA_LOCAL_MAX_BOW 3.5

#define NAPA_LINEAR_MARGIN_CELLS 2.5
#define NAPA_LINEAR_MARGIN_PIXELS 10
#define NAPA_LINEAR_MIN_CONTRAST 1.0

#define NAPA_FADE_BIAS 0.1
#define NAPA_FADE_WIDTH_RATIO 0.1
#define NAPA_FADE_BOW 0.1
#define NAPA_FADE_EDGE 0.1
#define NAPA_FADE_MOVE 0.1
#define NAPA_FADE_AGREEMENT 0.3
#define NAPA_FADE_CLIPPED_BIAS 0.015
#define NAPA_FADE_BIAS_STEP 0.05

#define NAPA_SOFT_LINE_SCALE 0.7
#define NAPA_SOFT_LINE_PASSES 4

#define NAPA_BOW_MIN_SHARE 0.3
#define NAPA_BOW_LOPSIDED_CELLS 0.12
#define NAPA_LOCAL_MAX_WIDTH_RATIO 1.3

#define NAPA_SIDE_SAMPLES 96
#define NAPA_LENS_MIN_KAPPA 0.02
#define NAPA_LENS_MIN_GAIN 0.3
#define NAPA_LENS_MAX_EXCESS 1.5
#define NAPA_LENS_MIN_SIDE_POINTS 6
/* 2x asymptotic white-noise F (~24); adjacent edge samples share blur. */
#define NAPA_LENS_MIN_F 48.0

#define NAPA_LENS_STRAIGHT_PX 0.02
#define NAPA_LENS_STRAIGHT_COARSE_PX 0.25
#define NAPA_LENS_KNOT_PX 20.0
#define NAPA_LENS_BIAS_STRAIGHT_PX 0.05
#define NAPA_LENS_MEMO_NEAR_PX 1.0

#define NAPA_TONE_MIN_SIDE 16.0
#define NAPA_TONE_MIN_FIT 0.94719
/* Motion blur under a gamma curve stretches one axis more than the other, lowering the separable Gaussian fit. */
#define NAPA_TONE_ANISO_MIN_FIT 0.85
#define NAPA_TONE_ANISO_MAX_CURVATURE (-0.25)
#define NAPA_TONE_ANISO_MIN_RATIO 1.4
#define NAPA_TONE_ANISO_MIN_BLUR 0.24
/* Only promote the widest side past the edge-width gate when sides are genuinely anisotropic and multi-pixel wide. */
#define NAPA_TONE_WIDE_MIN_PX 3.0
#define NAPA_TONE_MAX_CURVATURE (-0.1)
#define NAPA_TONE_SCREEN_CURVATURE 0.1
#define NAPA_TONE_MIN_BLUR 0.2
#define NAPA_TONE_MIN_EDGE_CELLS 0.7
#define NAPA_TONE_MAX_CELL 98.0
#define NAPA_TONE_SIGMAS 11
#define NAPA_TONE_START 4
#define NAPA_TONE_STRAIGHT_EDGE_CELLS 0.8
#define NAPA_TONE_STRAIGHT_MIN_CURVATURE 0.0
#define NAPA_TONE_STRAIGHT_MAX_CURVATURE 0.5
/* Self-calibrated per-tag gamma linearization (default mode, tag36h11). */
#define NAPA_TONE_GAMMA_MIN 1.30               /* reject near-linear curves (avoid moving linear images) */
#define NAPA_TONE_GAMMA_MAX 2.8                /* reject extreme non-physical power curves instead of clamping */
#define NAPA_TONE_GAMMA_SOLVER_MAX 3.0         /* upper bisection bracket; must satisfy val(hi) > 0 */
#define NAPA_TONE_GAMMA_ANISO_EDGE_CELLS 0.35  /* relaxed cell-width floor for anisotropic motion blur */
#define NAPA_TONE_GAMMA_MAX_REACH_CELLS 0.60   /* maximum linearized refit search reach in cells */
#define NAPA_TONE_GAMMA_RETRY_MOVE_PX 0.5      /* re-measure and refine a second time after large shift */
/* Fixed gamma=2.2 crop retry when raw refinement fails on an already-decoded strong-code candidate. */
#define NAPA_GAMMA_FALLBACK_MIN_NBITS 25       /* exclude low-distance families (e.g. tag16h5) */
#define NAPA_GAMMA_FALLBACK_MIN_CELL_PX 2.5    /* exclude tiny unresolved tags */

#define NAPA_ALIGN_MAX_RING_ERROR 0.35
#define NAPA_ALIGN_MIN_FIT 0.93
#define NAPA_ALIGN_MIN_BLUR 0.35
#define NAPA_ALIGN_MIN_ANISOTROPY 1.5
#define NAPA_ALIGN_MIN_GAIN 0.001
#define NAPA_ALIGN_MIN_REL_GAIN 0.08
#define NAPA_ALIGN_MIN_GAIN_FLOOR 0.00025
#define NAPA_ALIGN_ITERATIONS 2

#define NAPA_SOFT_MIN_SIDE 8.172
#define NAPA_SOFT_MAX_SIDE 18.933
#define NAPA_SOFT_MIN_CONTRAST 50.0
#define NAPA_SOFT_MAX_CONTRAST 238.118
#define NAPA_SOFT_MIN_SPREAD 0.4338
#define NAPA_SOFT_MAX_SPREAD 1.2
#define NAPA_SOFT_MIN_DARK_BORDER 24
#define NAPA_SOFT_MAX_BORDER_Z 0.75
#define NAPA_SOFT_MIN_NCC 0.900182
#define NAPA_SOFT_MIN_LEAD 0.626128
#define NAPA_SOFT_MIN_SEPARATION 0.606306
#define NAPA_SOFT_MIN_NONTAG_LEAD 0.058770
#define NAPA_SOFT_SAMPLES 30
#define NAPA_SOFT_AREA (NAPA_SOFT_SAMPLES * NAPA_SOFT_SAMPLES)
#define NAPA_SOFT_FIRST_BIN 15
#define NAPA_SOFT_BINS 20
#define NAPA_SOFT_NONTAGS 8
#define NAPA_SOFT_IDS ((int)(sizeof napa_tag36h11_codes / sizeof napa_tag36h11_codes[0]))
#define NAPA_SOFT_CODES (4 * NAPA_SOFT_IDS)

#define NAPA_BLOCKED_MAX_AREA 16
#define NAPA_BLOCKED_MAX_SPAN 0.2
#define NAPA_BLOCKED_MIN_WRONG 4
#define NAPA_BLOCKED_MAX_WRONG 16

#define NAPA_SOFT_FIT 38 /* constant + base + 36 payload cells */
#define NAPA_SOFT_MAX_DISAGREEMENT 0.0406

#define NAPA_HI 192
/* Fine search: stride-2 blobs from NAPA_FINE_MIN_SAMPLES samples to NAPA_FINE_MAX_PX pixels across that did not read
   get a second look at stride 1, with NAPA_FINE_MARGIN_PX around them, under the rules of min_tag_px
   NAPA_FINE_TAG_PX and for blobs up to NAPA_FINE_BAND_PX. Skipped when the windows pass 1/NAPA_FINE_BUDGET of the
   frame. Three-sample blobs were 29% of the blobs looked at and 4% of the tags found: left out. */
#define NAPA_FINE_MIN_SAMPLES 4
#define NAPA_FINE_MAX_PX 64
#define NAPA_FINE_MARGIN_PX 4
#define NAPA_FINE_TAG_PX 8
#define NAPA_FINE_BAND_PX 72
#define NAPA_FINE_BUDGET 4
#define NAPA_LAST 144
#define NAPA_CROSSING_CELLS 0.6
#define NAPA_FINAL_POINTS 96
#define NAPA_SLENDER_ASPECT 4

#define NAPA_SIDE_MARGIN 0.12
#define NAPA_SIDE_MIN_MARGIN 0.02
#define NAPA_SIDE_MARGIN_WINDOWS 0.5
#define NAPA_SIDE_MARGIN_PIXELS 3.0
#define NAPA_SIDE_END_MIN_STRENGTH 0.6
#define NAPA_SIDE_END_MAX_STRENGTH 1.67
#define NAPA_SIDE_END_REACH_CELLS 0.1
#define NAPA_POLISH_MAX_EDGE_CELLS 0.6
#define NAPA_BORDER_CELL_REACH 0.07
#define NAPA_BORDER_CELLS_MAX 64
#define NAPA_BALANCE_MIN_CELL 2.4
#define NAPA_BALANCE_MAX_MOVE 0.12

#define NAPA_REGION 64
#define NAPA_FLOOR_SIGMAS 6.0
#define NAPA_FLOOR_CAP 64
#define NAPA_NOISY_FLOOR 42
#define NAPA_BOXED_FLOOR_CAP 128
#define NAPA_BOX_SIGMAS 7.0
/* P(|d| < 1.5) * median = 3 * 0.6745 / sqrt(2 * pi) for Gaussian diffs. */
#define NAPA_NEAR_EQUAL 0.807
#define NAPA_NOISE_EXCESS 6.0

/* x != 0. */
#if defined(NAPA_MSVC) && (defined(_M_X64) || defined(_M_ARM64))
static inline int napa_ctz64(uint64_t x) {
    unsigned long i;
    _BitScanForward64(&i, x);
    return (int)i;
}
static inline int napa_clz64(uint64_t x) {
    unsigned long i;
    _BitScanReverse64(&i, x);
    return 63 - (int)i;
}
#elif defined(__GNUC__) || defined(__clang__)
#define napa_ctz64(x) __builtin_ctzll(x)
#define napa_clz64(x) __builtin_clzll(x)
#else
static int napa_ctz64(uint64_t x) {
    static const uint8_t debruijn[64] = {
        0, 1, 2, 53, 3, 7, 54, 27, 4, 38, 41, 8, 34, 55, 48, 28,
        62, 5, 39, 46, 44, 42, 22, 9, 24, 35, 59, 56, 49, 18, 29, 11,
        63, 52, 6, 26, 37, 40, 33, 47, 61, 45, 43, 21, 23, 58, 17, 10,
        51, 25, 36, 32, 60, 20, 57, 16, 50, 31, 19, 15, 30, 14, 13, 12};
    return debruijn[((x & (0 - x)) * UINT64_C(0x022fdd63cc95386d)) >> 58];
}
static int napa_clz64(uint64_t x) {
    int n = 0;
    if (!(x >> 32)) n += 32, x <<= 32;
    if (!(x >> 48)) n += 16, x <<= 16;
    if (!(x >> 56)) n += 8, x <<= 8;
    if (!(x >> 60)) n += 4, x <<= 4;
    if (!(x >> 62)) n += 2, x <<= 2;
    return n + (int)!(x >> 63);
}
#endif
