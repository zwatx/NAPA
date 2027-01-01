/* NAPA. Copyright (c) 2026 Zachary Wilson.
 * SPDX-License-Identifier: GPL-3.0-only. Also available under a commercial license: see NOTICE.
 * Copies and works based on this file must keep this notice and credit Zachary Wilson. */

#if defined(__linux__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#if !defined(NAPA_NO_SIMD) && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
#define NAPA_SSE2 1
#endif

/* MSVC proper, not clang-cl. Tests also set it under GCC (tests/msvc_shape) to build the MSVC code shape. */
#if defined(_MSC_VER) && !defined(__clang__)
#define NAPA_MSVC 1
#endif
#ifdef NAPA_MSVC
#include <intrin.h>
#ifdef _MSC_VER
/* C4752 suggests /arch:AVX for AVX intrinsics; they run only behind the CPUID check. */
#pragma warning(disable : 4752)
#pragma fp_contract(off)
#endif
#endif

#ifdef NAPA_SSE2
#include <emmintrin.h>
/* Runtime-dispatched SSSE3/SSE4.1/POPCNT/BMI2/AVX2 kernels: GCC and clang (clang-cl too) compile them with
 * target attributes, MSVC (x64 only) compiles the intrinsics without. */
#if ((defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))) || \
    (defined(NAPA_MSVC) && defined(_M_X64))
#include <tmmintrin.h>
#include <smmintrin.h>
#include <immintrin.h>
#define NAPA_SSSE3_DISPATCH 1
#define NAPA_AVX2_DISPATCH 1
#if defined(__x86_64__) || defined(_M_X64)
#define NAPA_SSE41_DISPATCH 1
#endif
#if defined(_MSC_VER)
#include <intrin.h>
#elif !defined(NAPA_MSVC)
#include <cpuid.h>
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

#define NAPA_BUILDING_CORE 1
#include "napa_core.h"
#include "families.h"

#ifdef _MSC_VER
#define NAPA_RESTRICT __restrict
#else
#define NAPA_RESTRICT restrict
#endif

#if defined(__GNUC__) || defined(__clang__)
#define NAPA_FORCE_INLINE inline __attribute__((always_inline))
#define NAPA_NOINLINE __attribute__((noinline))
#define NAPA_ALIGN64 __attribute__((aligned(64)))
#elif defined(_MSC_VER)
#define NAPA_FORCE_INLINE __forceinline
#define NAPA_NOINLINE __declspec(noinline)
#define NAPA_ALIGN64 __declspec(align(64))
#else
#define NAPA_FORCE_INLINE inline
#define NAPA_NOINLINE
#define NAPA_ALIGN64
#endif

#ifdef NAPA_SSSE3_DISPATCH
/* Dispatched kernels stay NAPA_NOINLINE: MSVC has no target attribute, and a kernel inlined into its caller could
 * have instructions scheduled ahead of the CPU check. */
#ifdef NAPA_MSVC
#define NAPA_TARGET(isa)
#define NAPA_HW_POPCOUNT64(x) ((int)__popcnt64(x))
/* MSVC leaves upper YMM halves dirty for the legacy-SSE code that follows. */
#define NAPA_AVX2_LEAVE() _mm256_zeroupper()
#else
#define NAPA_TARGET(isa) __attribute__((target(isa)))
#define NAPA_HW_POPCOUNT64(x) __builtin_popcountll(x)
#define NAPA_AVX2_LEAVE() ((void)0)
#endif
#endif

/* Single-TU build: core/ units are order-dependent and compiled only via these includes. */
#include "core/threads.c"
#include "core/types.c"
#include "core/portable_math.c"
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
#include "core/detect_fine.c"
#include "core/payload_read.c"
#include "core/detect_memo.c"
#include "core/lanes.c"
#include "core/edge_response.c"
#include "core/tag_edges.c"
#include "core/tag_edge_blur.c"
#include "core/detect_refine.c"
#include "core/detect_pass.c"
#include "core/detect_soft.c"
#include "core/pose.c"
#include "core/pose_several.c"
#include "core/api.c"
