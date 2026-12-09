/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */
/*
 * Napa core: a sparse-sampling ("rake") AprilTag detector in portable C99.
 *
 * Pipeline per frame, level by level (each level doubles the sampling stride, except that an ordinary
 * pass skips from stride two straight to stride eight; see detect_pass):
 *   1. Rake: point-sample the image every 3/4 of the smallest cell. A tag's black border is one
 *      cell wide, so every border crossing contains a sample from its dark core. Coarser levels
 *      take every second (or fourth) sample of the level before.
 *   2. Threshold each sample against its 4x4-tile min/max over a 3x3 tile neighbourhood; on a
 *      stride-two pass, also against its 2x2 half tiles' neighbourhood (NAPA_HALF_CAP). Tiles
 *      without contrast are skipped outright: they cannot contain a tag edge. Rows of dark
 *      samples become runs (SIMD compare and bit masks), joined into blobs by union-find.
 *   3. Keep tag-sized, tag-shaped blobs; each one's extreme points give a rough quad.
 *   4. Fit each side to its full-resolution edge along the normal, decode once cheaply to reject
 *      non-tags, then refine coarse to fine and intersect the four lines for the corners.
 *   5. Sample the family's cell grid through the homography and decode. Multi-index hashing
 *      narrows the rotated codewords to those sharing a block with the payload.
 *   6. Repair the cases a plain fit gets wrong: a quiet zone darker than the background, a side
 *      or a corner fitted one cell out, and edges biased by clipped (saturated) exposure.
 *
 * The library exposes a plain C ABI and uses the C math library and POSIX or Windows threads.
 */

#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

/* SSE2 is part of every x86-64 CPU; MSVC doesn't define __SSE2__, so check its macros too. */
#if !defined(NAPA_NO_SIMD) && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
#define NAPA_SSE2 1
#endif

#ifdef NAPA_SSE2
#include <emmintrin.h>
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <tmmintrin.h>
#if !defined(_MSC_VER)
#include <smmintrin.h>
#endif
#define NAPA_SSSE3_DISPATCH 1 /* SSSE3 isn't baseline x86-64: compiled per function, chosen at runtime */
#ifdef _MSC_VER
#include <intrin.h> /* clang-cl: __cpuid (see cpu_features) */
#endif
#endif
#elif defined(__ARM_NEON) && !defined(NAPA_NO_SIMD)
#include <arm_neon.h>
#define NAPA_NEON 1
#ifdef __aarch64__
#define NAPA_NEON64 1
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#define NAPA_NEON64_LE 1
#endif
#endif
#endif

#include "napa_core.h"
#include "families.h"

/* The core is one translation unit: the parts below hold its sections, in order, and are compiled only through these
 * includes, so every function stays static and inlinable. Build and test against this file, never a part alone. */

#include "core/threads.c"
#include "core/types.c"
#include "core/family.c"
#include "core/lifecycle.c"
#include "core/sampling.c"
#include "core/threshold.c"
#include "core/rake.c"
#include "core/rake_label.c"
#include "core/rake_row_pairs.c"
#include "core/rake_threshold_index.c"
#include "core/banded_labelling.c"
#include "core/geometry.c"
#include "core/lens.c"
#include "core/fit_sides.c"
#include "core/quad_sampling.c"
#include "core/border_read.c"
#include "core/tiny_tags.c"
#include "core/decode_quad.c"
#include "core/components.c"
#include "core/detect_floors.c"
#include "core/detect_tone.c"
#include "core/detect_outline.c"
#include "core/detect_memo.c"
#include "core/detect_refine.c"
#include "core/detect_pass.c"
#include "core/detect_soft.c"
#include "core/api.c"
