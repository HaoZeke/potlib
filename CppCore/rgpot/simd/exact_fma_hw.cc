// MIT License
// Copyright 2023--present rgpot developers

#include "rgpot/simd/exact_fma.hpp"

#if defined(_M_X64) && defined(_MSC_VER)
#include <immintrin.h>
#include <intrin.h>
#endif

namespace rgpot::simd {

// On GNU-compatible x86 builds, exp.cc provides the hardware FMA.
// A weak copy here would stay in .text with no symbol after the link picks
// the strong one, and the instruction set architecture (ISA) audit cannot
// name it.

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
namespace detail {
// xgetbv runs only after CPUID reports OSXSAVE, so it cannot fault.
bool cpuid_fma_usable() {
  unsigned int eax = 0;
  unsigned int ebx = 0;
  unsigned int ecx = 0;
  unsigned int edx = 0;
  __asm__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(0u), "c"(0u));
  if (eax < 1u) {
    return false;
  }
  __asm__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(1u), "c"(0u));
  constexpr unsigned int kFma = 1u << 12;
  constexpr unsigned int kOsxsave = 1u << 27;
  constexpr unsigned int kAvx = 1u << 28;
  if ((ecx & (kFma | kOsxsave | kAvx)) != (kFma | kOsxsave | kAvx)) {
    return false;
  }
  unsigned int xlo = 0;
  unsigned int xhi = 0;
  __asm__("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0u));
  (void)xhi;
  return (xlo & 6u) == 6u;
}
} // namespace detail
#elif defined(_M_X64) && defined(_MSC_VER)
// Keep the FMA instruction outside baseline callers, including under LTO.
__declspec(noinline) double exact_fma_hw(double a, double b, double c) {
  return _mm_cvtsd_f64(
      _mm_fmadd_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(c)));
}

namespace detail {
bool cpuid_fma_usable() {
  int info[4] = {};
  __cpuid(info, 0);
  if (info[0] < 1) {
    return false;
  }
  __cpuid(info, 1);
  const unsigned ecx = static_cast<unsigned>(info[2]);
  constexpr unsigned kFma = 1u << 12;
  constexpr unsigned kOsxsave = 1u << 27;
  constexpr unsigned kAvx = 1u << 28;
  if ((ecx & (kFma | kOsxsave | kAvx)) != (kFma | kOsxsave | kAvx)) {
    return false;
  }
  // Same XCR0 mask as the GCC path: XMM and YMM state must be saved.
  const unsigned long long xcr0 = _xgetbv(0);
  return (xcr0 & 6ull) == 6ull;
}
} // namespace detail
#endif

} // namespace rgpot::simd
