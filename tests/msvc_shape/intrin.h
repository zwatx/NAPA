/* GCC/clang stand-in for MSVC's <intrin.h>, so the core's MSVC code shape (NAPA_MSVC: no target attributes, MSVC
 * intrinsics) can be built and tested off Windows. The instruction sets must then be enabled for the whole file:
 *   gcc -DNAPA_MSVC=1 -D_M_X64=100 -mavx2 -mbmi2 -mpopcnt -msse4.1 -mxsave -Itests/msvc_shape ... */
#ifndef NAPA_TEST_MSVC_INTRIN_H
#define NAPA_TEST_MSVC_INTRIN_H
#include <cpuid.h>
#include <immintrin.h>

#define __declspec(x) napa_declspec_##x
#define napa_declspec_align(n) __attribute__((aligned(n)))

static inline unsigned char _BitScanForward64(unsigned long *index, unsigned long long mask) {
    *index = (unsigned long)__builtin_ctzll(mask);
    return mask != 0;
}
static inline unsigned char _BitScanReverse64(unsigned long *index, unsigned long long mask) {
    *index = (unsigned long)(63 - __builtin_clzll(mask));
    return mask != 0;
}
static inline unsigned long long __popcnt64(unsigned long long x) { return (unsigned long long)__builtin_popcountll(x); }
#endif
