/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/* Part of napa_core.c's single translation unit, included there and not compiled on its own:
 * tuning constants for thresholding, fitting and decoding, and bit-scan helpers. */

/* ---------------------------------------------------------------- threshold */

/* The finest level of a search that samples every other pixel also judges each sample against the 3x3 neighbourhood
 * of 2x2 half tiles around it, a 12 px window inside the tiles' 24 px one: nothing in the brightest NAPA_HALF_CAP
 * sixteenths of that small range is dark, whatever the wide window says. A tag's grey margin, or a pale quiet zone
 * beside a white wall, is then light beside the black border instead of joining it to the background. Where the small
 * neighbourhood is flat the wide threshold stands alone, so wide borders stay solid, and a threshold is only ever
 * lowered: dark samples are a subset of what the tiles alone would give. */
#define NAPA_HALF_CAP 6
#if NAPA_HALF_CAP != 6
#error "the SIMD half-tile caps compute 6/16 of the range as three rounded averages"
#endif
/* The finest level, and the next unless that one is every pixel, only search neighbourhoods at least this many
 * times the minimum contrast. A tag's border against its quiet zone clears it easily; flat, noisy texture doesn't.
 * With every pixel sampled, tiny tags need the next level's weak signal to be searched at all. */
#define NAPA_FINEST_CONTRAST_NUM 12
#define NAPA_FINEST_CONTRAST_DEN 5
/* Cells below this sampling width retain the pre-crossing side estimate during refinement. */
#define NAPA_SMALL_CELL_PX 1.8
/* A min_tag_px (pixels) below this turns on the compact search for tiny 8-cell tags. */
#define NAPA_COMPACT_TAG_PX 16
static inline int compact_search(const napa_params *p) { return p->min_tag_px < NAPA_COMPACT_TAG_PX; }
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
 * blur and tone, and these limits say when to trust that: smallest tag side in pixels, fit quality (the share of
 * the standardized samples' variance the tone model explains), how clearly curved
 * the tone must be, the least blur (in cells) on a side, and the edge width below which a tag is too sharp to bother. */
#define NAPA_TONE_MIN_SIDE 16.0
#define NAPA_TONE_MIN_FIT 0.94719
#define NAPA_TONE_MAX_CURVATURE (-0.1)
#define NAPA_TONE_SCREEN_CURVATURE 0.1 /* a quick screen reading above this curvature means a straight tone */
#define NAPA_TONE_MIN_BLUR 0.2
#define NAPA_TONE_MIN_EDGE_CELLS 0.7
#define NAPA_TONE_MAX_CELL 98.0 /* the widest cell, in pixels, whose sides are read for tone */
#define NAPA_TONE_SIGMAS 11 /* blur kernels, 0.06 cells apart from 0.06 */
#define NAPA_TONE_START 4 /* the kernel the search starts from (0.3 cells) */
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
#define NAPA_SOFT_SAMPLES 30 /* samples across the tag, each way */
#define NAPA_SOFT_AREA (NAPA_SOFT_SAMPLES * NAPA_SOFT_SAMPLES)
/* Blur bins, in steps of 0.02 cells: only those the side limits above can reach. */
#define NAPA_SOFT_FIRST_BIN 15
#define NAPA_SOFT_BINS 20
#define NAPA_SOFT_NONTAGS 8 /* non-tag payload patterns (nontag_payload) */
#define NAPA_SOFT_IDS ((int)(sizeof napa_tag36h11_codes / sizeof napa_tag36h11_codes[0]))
#define NAPA_SOFT_CODES (4 * NAPA_SOFT_IDS)
/* A blocked payload: a code explains a failed read if every wrong cell lies in one rectangle of at most this many cells
 * whose samples are this flat, as a fraction of the tag's contrast. A random payload does that rarely, whatever the size. */
#define NAPA_BLOCKED_MAX_AREA 16
#define NAPA_BLOCKED_MAX_SPAN 0.2
#define NAPA_BLOCKED_MIN_WRONG 4
#define NAPA_BLOCKED_MAX_WRONG 16
/* Fit the payload cells freely: how much of their amplitude may contradict the winning code. */
#define NAPA_SOFT_FIT 38 /* unknowns: a constant, the base and the 36 payload cells */
#define NAPA_SOFT_MAX_DISAGREEMENT 0.0406
/* A level keeps blobs whose bounding box spans up to NAPA_HI samples: a tag stays isolated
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
#define NAPA_SLENDER_ASPECT 4 /* a box at least this many times longer than wide is a stroke, not a tag */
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
#define NAPA_BORDER_CELLS_MAX 64 /* border-cell width readings kept per tag */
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
 * It only applies where the differences are spread like noise (noise_like): a dense board of small tags also has a
 * wide spread, from its cell edges, and keeps NAPA_FLOOR_CAP. */
#define NAPA_BOXED_FLOOR_CAP 128
#define NAPA_BOX_SIGMAS 7.0
/* Gaussian noise whose neighbouring-sample differences have median m leaves about NAPA_NEAR_EQUAL / m of them within
 * one level of zero: P(|d| < 1.5) = 3 / (sqrt(2 pi) sigma_d) for sigma_d = m / 0.6745, accurate to 1% at the medians
 * (m >= 8) that put a boxed floor above NAPA_FLOOR_CAP. Noise passes unless the near-equal count exceeds that by
 * NAPA_NOISE_EXCESS standard deviations of a Poisson count; flat cells and other flat areas give far more. */
#define NAPA_NEAR_EQUAL 0.807
#define NAPA_NOISE_EXCESS 6.0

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
