// Arithmetic with ONE answer on every machine ("portable numerics": docs/DESIGN.md, "Releases and portable numerics").
//
// A swarm computes ONE model on many machines - an Intel server with AVX-512, a laptop with AVX2, an old Xeon with SSE only, a Raspberry Pi - and the machines
// must agree on every bit, or the same step trained on two of them gives two different models. So a result here may depend on IEEE-754 binary32
//     + - * / sqrt and the FUSED multiply-add (each correctly rounded: the standard fixes the bits)
// and on nothing else. In particular NOT on
//   - libm: exp, log, tanh, cos, pow differ between glibc versions, between libm and the compiler's vector libraries, between compilers
//   - std::hash, std::normal_distribution, std::discrete_distribution (the standard leaves their algorithms to the implementation)
//   - -ffast-math / FMA contraction (the compiler fuses a*b+c where it likes, reassociates sums, flushes denormals): the build says -fno-fast-math -ffp-contract=off
//   - the order a compiler or an instruction set picks for a sum (a vector reduce instruction, an auto-vectorized loop): every sum here has ONE written order
// Everything else is built from those operations, in a fixed order, below. The AVX-512 kernels (activation.hpp, attention.hpp, gemm.hpp) are the SAME computations in
// registers: tests/test_fmath.cpp checks, bit for bit, that they agree with these scalar definitions, and tests/portable_demo.sh that builds for different
// instruction sets and compilers train the same weights.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#if defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
#endif

#ifdef __FAST_MATH__
#error "synczero must not be built with -ffast-math: its arithmetic is defined bit for bit, the same on every machine (docs/DESIGN.md, Releases and portable numerics)"
#endif

// does this build have a fused multiply-add instruction for float? (if not, fma() below does it in software - same bits, slower)
#if defined(__FMA__) || defined(__FP_FAST_FMAF) || defined(__aarch64__) || defined(__ARM_FEATURE_FMA) || (defined(__riscv) && defined(__riscv_flen))
#define SWARM_HW_FMA 1
#endif
#if defined(__AVX512F__) && !defined(SWARM_FORCE_SCALAR)
#include <immintrin.h>
#define SWARM_FM_AVX512 1
#endif

namespace swarm {
namespace fm {

// the bits of a float / double (a register move after optimization)
inline uint32_t f2u(float x) { uint32_t u; std::memcpy(&u, &x, 4); return u; }
inline float u2f(uint32_t u) { float x; std::memcpy(&x, &u, 4); return x; }
inline uint64_t d2u(double x) { uint64_t u; std::memcpy(&u, &x, 8); return u; }
inline double u2d(uint64_t u) { double x; std::memcpy(&x, &u, 8); return x; }

// ---- the fused multiply-add: round(a*b + c), ONE rounding --------------------------------------------------------------------------------------------------
// Without an FMA instruction (x86-64 before 2013, older ARM) it is made of double arithmetic: the product of two floats is exact in a double, the sum is
// rounded to ODD (a sticky last bit) so that the second rounding, to float, is the correctly rounded result (Boldo & Melquiond: 53 >= 24 + 2 bits).
inline float fma_soft(float a, float b, float c) {
  const double p = (double)a * (double)b, dc = (double)c;           // p is exact
  double s = p + dc;                                                  // rounded to nearest
  if (s - s == 0.0) {                                                 // finite
    const double bb = s - p, e = (p - (s - bb)) + (dc - bb);         // the exact error of that sum (Knuth's TwoSum)
    if (e != 0.0) {
      uint64_t u = d2u(s);
      if (!(u & 1)) { u += ((e > 0.0) == (s > 0.0)) ? 1 : (uint64_t)-1; s = u2d(u); }   // the neighbour on the side of the true value has an odd last bit
    }
  }
  return (float)s;
}
[[gnu::always_inline]] inline float fma(float a, float b, float c) {
#ifdef SWARM_HW_FMA
  return __builtin_fmaf(a, b, c);
#else
  return fma_soft(a, b, c);
#endif
}

// ---- exp, log, tanh, cos, pow: written with + - * / and fma only ------------------------------------------------------------------------------------------
constexpr float kExpHi = 88.3762626647949f, kExpLo = -88.3762626647949f, kLog2e = 1.44269504088896341f, kLn2Hi = 0.693359375f, kLn2Lo = -2.12194440e-4f;
constexpr float kExpP[6] = {1.9875691500E-4f, 1.3981999507E-3f, 8.3334519073E-3f, 4.1665795894E-2f, 1.6666665459E-1f, 5.0000001201E-1f};   // Cephes expf

// exp(x), about 1 ulp. x is clamped to [kExpLo, kExpHi] first (a NaN becomes kExpHi: the same as the vector instructions' min/max do). Below about -87.3 the result is 0.
[[gnu::always_inline]] inline float exp(float x) {
  x = x < kExpHi ? x : kExpHi;
  x = x > kExpLo ? x : kExpLo;
  const float t = x * kLog2e;
  const float k = (t + 12582912.f) - 12582912.f;                      // round to nearest even (1.5 * 2^23: the float's last bit is then the units bit)
  float r = fma(-k, kLn2Hi, x);
  r = fma(-k, kLn2Lo, r);
  float y = kExpP[0];
  y = fma(y, r, kExpP[1]); y = fma(y, r, kExpP[2]); y = fma(y, r, kExpP[3]); y = fma(y, r, kExpP[4]); y = fma(y, r, kExpP[5]);
  y = fma(y, r * r, r + 1.f);
  return y * u2f((uint32_t)((int32_t)k + 127) << 23);          // * 2^k
}
// tanh(u) = sign(u) * (1 - e) / (1 + e),  e = exp(-2|u|)   (never overflows)
[[gnu::always_inline]] inline float tanh(float u) {
  const uint32_t ub = f2u(u);
  const float e = exp(u2f(ub & 0x7FFFFFFFu) * -2.f);
  const float t = (1.f - e) / (1.f + e);
  return u2f(f2u(t) | (ub & 0x80000000u));
}
// natural logarithm, about 1 ulp (Cephes logf): x = m * 2^e with m in [sqrt(1/2), sqrt(2)), log(1+f) by a polynomial. 0 -> -inf, x < 0 -> NaN, inf and NaN stay.
inline float log(float x) {
  uint32_t b = f2u(x); int32_t sub = 0;
  if ((b & 0x7FFFFFFFu) == 0) return -__builtin_inff();               // +0, -0
  if (b >> 31) return __builtin_nanf("");                              // negative
  if (b >= 0x7F800000u) return b == 0x7F800000u ? x : x + x;           // +inf stays, NaN stays
  if (b < 0x00800000u) { b = f2u(x * 8388608.f); sub = 23; }   // subnormal: scale by 2^23
  int32_t e = (int32_t)(b >> 23) - 126 - sub;
  float m = u2f((b & 0x007FFFFFu) | 0x3F000000u);    // [0.5, 1)
  if (m < 0.707106781186547524f) { e -= 1; m = m + m - 1.f; } else m = m - 1.f;
  const float z = m * m, fe = (float)e;
  float y = 7.0376836292E-2f;
  y = fma(y, m, -1.1514610310E-1f); y = fma(y, m, 1.1676998740E-1f); y = fma(y, m, -1.2420140846E-1f); y = fma(y, m, 1.4249322787E-1f);
  y = fma(y, m, -1.6668057665E-1f); y = fma(y, m, 2.0000714765E-1f); y = fma(y, m, -2.4999993993E-1f); y = fma(y, m, 3.3333331174E-1f);
  y = y * m; y = y * z;
  y = fma(fe, -2.12194440E-4f, y);
  y = fma(-0.5f, z, y);
  float r = m + y;
  return fma(fe, 0.693359375f, r);
}
// cos(x) for x >= 0 (what the learning-rate schedule needs): x is brought into [0, pi] (cos is even and 2 pi periodic), cos(x) = -cos(pi - x) beyond pi/2,
// then the Taylor series to x^16 (error < 1e-12 in exact arithmetic)
inline float cos_pos(float x) {
  const float kPi = 3.14159265f, kTwoPi = 6.2831853f, kHalfPi = 1.57079633f;
  if (x > kPi) { x = x - kTwoPi * (float)(int)(x * 0.15915494f); if (x > kPi) x = kTwoPi - x; if (x < 0.f) x = -x; }
  const bool flip = x > kHalfPi; const float a = flip ? kPi - x : x, z = a * a;
  float p = 4.7794773e-14f;
  p = fma(p, z, -1.1470746e-11f); p = fma(p, z, 2.0876757e-9f); p = fma(p, z, -2.7557319e-7f); p = fma(p, z, 2.4801587e-5f);
  p = fma(p, z, -1.3888889e-3f); p = fma(p, z, 4.1666668e-2f); p = fma(p, z, -0.5f); p = fma(p, z, 1.f);
  return flip ? -p : p;
}
// b^n for an integer n >= 0 by repeated squaring, in double (every operation is IEEE-exact)
inline double pow_int(double b, int n) {
  double r = 1.0, s = b;
  for (unsigned e = n > 0 ? (unsigned)n : 0u; e; e >>= 1) { if (e & 1) r *= s; s *= s; }
  return r;
}

// ---- sums in ONE order -------------------------------------------------------------------------------------------------------------------------------
// The sum of 16 lanes as a fixed tree: lane i + lane i+8, then i + i+4, then i + i+2, then the two that are left. (It is what a vector reduce does on 16 lanes;
// written out, it is the same on every instruction set.)
[[gnu::always_inline]] inline float tree16(const float* a) {
  float t[8]; for (int i = 0; i < 8; i++) t[i] = a[i] + a[i + 8];
  const float u0 = t[0] + t[4], u1 = t[1] + t[5], u2 = t[2] + t[6], u3 = t[3] + t[7];
  return (u0 + u2) + (u1 + u3);
}
// sum over j < n of fa(j) * fb(j), the way a 16-lane vector unit computes it: lane l adds the terms j = l, l+16, l+32, ... (the first with a plain multiply, the rest
// by fma), the lanes are then added by tree16. A tail of fewer than 16 terms only reaches the first lanes; lanes that got no term count 0.
template <class FA, class FB> [[gnu::always_inline]] inline float dot_terms(int n, FA&& fa, FB&& fb) {
  float acc[16];
  if (n >= 16) {
    for (int l = 0; l < 16; l++) acc[l] = fa(l) * fb(l);
    int i = 16;
    for (; i + 16 <= n; i += 16) for (int l = 0; l < 16; l++) acc[l] = fma(fa(i + l), fb(i + l), acc[l]);
    for (int l = 0; i + l < n; l++) acc[l] = fma(fa(i + l), fb(i + l), acc[l]);
  } else {
    for (int l = 0; l < 16; l++) acc[l] = l < n ? fa(l) * fb(l) : 0.f;
  }
  return tree16(acc);
}
[[gnu::always_inline]] inline float dot16(const float* a, const float* b, int n) { return dot_terms(n, [=](int j) { return a[j]; }, [=](int j) { return b[j]; }); }
[[gnu::always_inline]] inline float sumsq16(const float* a, int n) { return dot16(a, a, n); }

#ifdef SWARM_FM_AVX512
// the same tree on a zmm register
inline float tree16_ps(__m512 v) {
  const __m256 lo = _mm512_castps512_ps256(v), hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1));
  const __m256 s8 = _mm256_add_ps(lo, hi);                                               // lane i + lane i+8
  const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));   // + i+4
  const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));                              // + i+2
  return _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1)));                      // + the last two
}
#endif

// ---- random numbers: the standard fixes mt19937_64's output, nothing else ----------------------------------------------------------------------------------
inline uint64_t hash_name(const std::string& s) { uint64_t h = 14695981039346656037ull; for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; } return h; }   // FNV-1a
inline float uniform24(std::mt19937_64& g) { return (float)(g() >> 40) * (1.0f / 16777216.0f); }       // [0, 1): 24 random bits, exact in a float
inline double uniform53(std::mt19937_64& g) { return (double)(g() >> 11) * (1.0 / 9007199254740992.0); }   // [0, 1): 53 random bits
// standard normal numbers by Marsaglia's polar method (two numbers per round; the second is kept for the next call)
struct Gauss {
  std::mt19937_64& g; bool has = false; float spare = 0.f;
  explicit Gauss(std::mt19937_64& rng) : g(rng) {}
  float operator()() {
    if (has) { has = false; return spare; }
    float u, v, s;
    do { u = 2.f * uniform24(g) - 1.f; v = 2.f * uniform24(g) - 1.f; s = u * u + v * v; } while (s >= 1.f || s == 0.f);
    const float f = __builtin_sqrtf(-2.f * fm::log(s) / s);
    spare = v * f; has = true; return u * f;
  }
};

// ---- the floating-point state of the process ---------------------------------------------------------------------------------------------------------
// Round to nearest, no flush-to-zero, no denormals-are-zero: what the arithmetic above assumes. (A library linked with -ffast-math can change it at startup.)
inline void set_default_fp_state() {
#if defined(__x86_64__) || defined(__i386__)
  _mm_setcsr(0x1F80u);
#endif
}

}  // namespace fm
}  // namespace swarm
