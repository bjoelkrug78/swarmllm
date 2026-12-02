// GELU (tanh form) for whole arrays: AVX-512 vector code, split over the thread pool for big arrays. EVERY path that applies GELU
// (training forward, training backward, cached inference, workers) calls these two functions, so they all produce the same bits.
// The operation is elementwise, so the result of an element does not depend on how the array is chunked, aligned or threaded.
// The vector code and the scalar code (any machine without AVX-512) are the SAME computation, written with fmath.hpp's exp/tanh and fma: they agree bit for bit
// (tests/test_fmath.cpp), so a node without AVX-512 and a node with it train the same weights.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include "fmath.hpp"
#include "parallel.hpp"
#if defined(__AVX512F__) && !defined(SWARM_FORCE_SCALAR)
#include <immintrin.h>
#define SWARM_ACT_AVX512 1
#endif

namespace swarm {
namespace act {

constexpr float kC0 = 0.7978845608f, kC1 = 0.044715f;   // sqrt(2/pi), cubic coefficient

#ifdef SWARM_ACT_AVX512
// exp(x), Cephes polynomial (about 1 ulp), x clamped to the float range: fm::exp (fmath.hpp) on 16 lanes - the same operations, the same constants.
inline __m512 exp_ps(__m512 x) {
  x = _mm512_max_ps(_mm512_min_ps(x, _mm512_set1_ps(fm::kExpHi)), _mm512_set1_ps(fm::kExpLo));
  __m512 k = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(fm::kLog2e)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m512 r = _mm512_fnmadd_ps(k, _mm512_set1_ps(fm::kLn2Hi), x);
  r = _mm512_fnmadd_ps(k, _mm512_set1_ps(fm::kLn2Lo), r);
  __m512 y = _mm512_set1_ps(fm::kExpP[0]);
  for (int i = 1; i < 6; i++) y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(fm::kExpP[i]));
  y = _mm512_fmadd_ps(y, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.f)));
  __m512i e = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(k), _mm512_set1_epi32(127)), 23);
  return _mm512_mul_ps(y, _mm512_castsi512_ps(e));
}
// tanh(u) = sign(u) * (1 - e) / (1 + e),  e = exp(-2|u|)   (never overflows)
inline __m512 tanh_ps(__m512 u) {
  const __m512 one = _mm512_set1_ps(1.f);
  __m512 e = exp_ps(_mm512_mul_ps(_mm512_andnot_ps(_mm512_set1_ps(-0.f), u), _mm512_set1_ps(-2.f)));
  __m512 t = _mm512_div_ps(_mm512_sub_ps(one, e), _mm512_add_ps(one, e));
  return _mm512_or_ps(t, _mm512_and_ps(u, _mm512_set1_ps(-0.f)));
}
inline __m512 u_of(__m512 x) {  // u = c0 * (x + c1 * x^3)
  __m512 x3 = _mm512_mul_ps(_mm512_mul_ps(x, x), x);
  return _mm512_mul_ps(_mm512_set1_ps(kC0), _mm512_fmadd_ps(_mm512_set1_ps(kC1), x3, x));
}
inline __m512 gelu_ps(__m512 x) {
  __m512 th = tanh_ps(u_of(x));
  return _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(0.5f), x), _mm512_add_ps(_mm512_set1_ps(1.f), th));
}
inline __m512 gelu_grad_ps(__m512 x) {  // d/dx of gelu
  const __m512 one = _mm512_set1_ps(1.f), half = _mm512_set1_ps(0.5f);
  __m512 th = tanh_ps(u_of(x));
  __m512 du = _mm512_mul_ps(_mm512_set1_ps(kC0), _mm512_fmadd_ps(_mm512_set1_ps(3.f * kC1), _mm512_mul_ps(x, x), one));
  __m512 sech2 = _mm512_fnmadd_ps(th, th, one);
  __m512 b = _mm512_mul_ps(_mm512_mul_ps(_mm512_mul_ps(half, x), sech2), du);
  return _mm512_add_ps(_mm512_mul_ps(half, _mm512_add_ps(one, th)), b);
}
#endif

// the scalar definitions - what the vector code above computes in every lane (and what a machine without AVX-512 runs)
[[gnu::always_inline]] inline float u_of1(float x) { const float x3 = (x * x) * x; return kC0 * fm::fma(kC1, x3, x); }
[[gnu::always_inline]] inline float gelu1(float x) { const float th = fm::tanh(u_of1(x)); return (0.5f * x) * (1.f + th); }
[[gnu::always_inline]] inline float gelu_grad1(float x) {
  const float th = fm::tanh(u_of1(x));
  const float du = kC0 * fm::fma(3.f * kC1, x * x, 1.f), sech2 = fm::fma(-th, th, 1.f);
  const float b = ((0.5f * x) * sech2) * du;
  return (0.5f * (1.f + th)) + b;
}

template <class F> inline void for_chunks(size_t n, F f) { for_blocks(n, 16384, n >= 65536, f); }   // f(lo, hi) on 16384-element chunks

// a[i] = gelu(h[i])    (a may equal h)
inline void gelu_forward(const float* h, float* a, size_t n) {
  for_chunks(n, [&](size_t lo, size_t hi) {
#ifdef SWARM_ACT_AVX512
    for (size_t i = lo; i < hi; i += 16) {
      __mmask16 m = hi - i >= 16 ? (__mmask16)0xFFFF : (__mmask16)((1u << (hi - i)) - 1);
      _mm512_mask_storeu_ps(a + i, m, gelu_ps(_mm512_maskz_loadu_ps(m, h + i)));
    }
#else
    for (size_t i = lo; i < hi; i++) a[i] = gelu1(h[i]);
#endif
  });
}
// da[i] *= gelu'(h[i])
inline void gelu_backward(const float* h, float* da, size_t n) {
  for_chunks(n, [&](size_t lo, size_t hi) {
#ifdef SWARM_ACT_AVX512
    for (size_t i = lo; i < hi; i += 16) {
      __mmask16 m = hi - i >= 16 ? (__mmask16)0xFFFF : (__mmask16)((1u << (hi - i)) - 1);
      _mm512_mask_storeu_ps(da + i, m, _mm512_mul_ps(_mm512_maskz_loadu_ps(m, da + i), gelu_grad_ps(_mm512_maskz_loadu_ps(m, h + i))));
    }
#else
    for (size_t i = lo; i < hi; i++) da[i] *= gelu_grad1(h[i]);
#endif
  });
}

}  // namespace act
}  // namespace swarm
