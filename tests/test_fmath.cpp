// The deterministic arithmetic of src/fmath.hpp ("portable numerics"): its accuracy against libm in double precision, the software fused multiply-add against the hardware one,
// the AVX-512 kernels against the scalar definitions - BIT FOR BIT - and a fixed sweep through every function that must hash to the same value on every machine and every
// compiler (the same constant is checked by the build on an x86-64 baseline machine, on AVX2, on AVX-512, with GCC and with clang: tests/portable_demo.sh).
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "model.hpp"
#include "numerics.hpp"

using namespace swarm;
#define CHECK(c, ...) do { if (!(c)) { printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); return 1; } } while (0)

static uint32_t bits(float x) { return fm::f2u(x); }
static float rand_float_bits(std::mt19937_64& g) { return fm::u2f((uint32_t)g()); }   // any bit pattern: normals, subnormals, zeros, infinities, NaNs
static bool same_float(float a, float b) { return (std::isnan(a) && std::isnan(b)) || bits(a) == bits(b); }
static void mix(uint64_t& h, uint32_t v) { h ^= v; h *= 1099511628211ull; }

int main() {
  std::mt19937_64 g(12345);
  // ---- the software fma is the fused multiply-add: round(a*b + c), one rounding. Against the hardware instruction wherever the machine has one.
#ifdef SWARM_HW_FMA
  {
    long n = 0, bad = 0;
    auto check = [&](float a, float b, float c) { n++; const float h = __builtin_fmaf(a, b, c), s = fm::fma_soft(a, b, c); if (!same_float(h, s)) { if (bad++ < 5) printf("  fma_soft(%a, %a, %a) = %a, hardware %a\n", a, b, c, s, h); } };
    for (int i = 0; i < 4000000; i++) check(rand_float_bits(g), rand_float_bits(g), rand_float_bits(g));          // any bits at all
    std::uniform_real_distribution<float> U(-2.f, 2.f);
    for (int i = 0; i < 4000000; i++) { const float a = U(g), b = U(g); check(a, b, -(a * b)); check(a, b, -(a * b) + U(g) * 1e-6f); }   // cancellation
    for (int i = 0; i < 4000000; i++) {                      // a sum that lands near the middle between two floats: c a few bits below the product (the double-rounding trap)
      const float a = U(g), b = U(g), p = a * b; const int sh = 18 + (int)(g() % 14); const uint32_t m = (uint32_t)g() & 0xFFFFFFu;
      const float c = std::ldexp((float)m, std::ilogb(p == 0.f ? 1.f : p) - sh - 23) * ((g() & 1) ? 1.f : -1.f); check(a, b, c); check(a, b, -p + c);
    }
    for (int i = 0; i < 1000000; i++) { const float a = std::ldexp(U(g), -60 - (int)(g() % 80)), b = std::ldexp(U(g), -40 - (int)(g() % 60)); check(a, b, std::ldexp(U(g), -140)); }   // subnormal results
    CHECK(bad == 0, "the software fma differs from the hardware one in %ld of %ld cases", bad, n);
    printf("fma: the software fused multiply-add equals the hardware instruction in %ld cases (random bits, cancellation, near-midpoint sums, subnormals)\n", n);
  }
#else
  puts("fma: this build has no FMA instruction: every fused multiply-add is computed in software (fm::fma_soft)");
#endif
  // ---- accuracy against libm, in double
  {
    double e_exp = 0, e_log = 0, e_tanh = 0, e_cos = 0, e_pow = 0;
    std::uniform_real_distribution<double> U(-87.0, 87.0);
    for (int i = 0; i < 2000000; i++) { const float x = (float)U(g); e_exp = std::max(e_exp, std::fabs(fm::exp(x) / std::exp((double)x) - 1.0)); }
    CHECK(e_exp < 2.5e-7, "exp: relative error %.3g", e_exp);
    CHECK(fm::exp(0.f) == 1.f && fm::exp(-1000.f) == 0.f && std::isfinite(fm::exp(1000.f)) && fm::exp(-0.5f) > 0.f, "exp: special values");
    std::uniform_real_distribution<double> L(-69.0, 69.0);                         // x from 1e-30 to 1e30
    for (int i = 0; i < 2000000; i++) { const float x = (float)std::exp(L(g)); const double r = std::log((double)x); e_log = std::max(e_log, std::fabs(fm::log(x) - r) / std::max(1.0, std::fabs(r))); }
    CHECK(e_log < 3e-7, "log: error %.3g", e_log);
    CHECK(fm::log(1.f) == 0.f && fm::log(0.f) == -INFINITY && std::isnan(fm::log(-1.f)) && fm::log(INFINITY) == INFINITY && std::isnan(fm::log(NAN)) && fm::log(-0.f) == -INFINITY, "log: special values");
    { const float sub = 1e-40f; CHECK(std::fabs(fm::log(sub) - std::log((double)sub)) < 1e-4, "log: subnormal %.7g vs %.7g", fm::log(sub), std::log((double)sub)); }
    std::uniform_real_distribution<double> T(-12.0, 12.0);
    for (int i = 0; i < 2000000; i++) { const float u = (float)T(g); e_tanh = std::max(e_tanh, std::fabs(fm::tanh(u) - std::tanh((double)u))); }
    CHECK(e_tanh < 3e-7, "tanh: absolute error %.3g", e_tanh);
    CHECK(fm::tanh(0.f) == 0.f && bits(fm::tanh(-0.f)) == bits(-0.f) && fm::tanh(30.f) == 1.f && fm::tanh(-30.f) == -1.f && fm::tanh(INFINITY) == 1.f, "tanh: special values");
    double e_cos2 = 0;
    for (int i = 0; i < 1000000; i++) { const float x = (float)(g() % 3141593) * 1e-6f; e_cos = std::max(e_cos, std::fabs(fm::cos_pos(x) - std::cos((double)x))); }
    for (int i = 0; i < 1000000; i++) { const float x = (float)(g() % 12566371) * 1e-6f; e_cos2 = std::max(e_cos2, std::fabs(fm::cos_pos(x) - std::cos((double)x))); }
    CHECK(e_cos < 3e-7 && e_cos2 < 3e-6, "cos: error %.3g on [0, pi], %.3g on [0, 4 pi]", e_cos, e_cos2);
    for (int i = 0; i < 20000; i++) { const double b = 0.5 + 0.4999 * (double)(g() % 10000) / 10000.0; const int n = (int)(g() % 5000); const double ref = std::pow(b, n); if (ref > 1e-290) e_pow = std::max(e_pow, std::fabs(fm::pow_int(b, n) / ref - 1.0)); }
    CHECK(e_pow < 1e-12, "pow_int: relative error %.3g", e_pow);
    printf("accuracy against libm in double: exp %.2g (relative), log %.2g, tanh %.2g (absolute), cos %.2g on [0, pi], pow %.2g\n", e_exp, e_log, e_tanh, e_cos, e_pow);
  }
  // ---- the normal numbers: the right distribution, and not the library's
  {
    std::mt19937_64 r(7); fm::Gauss nd(r); double s = 0, s2 = 0; const int n = 2000000;
    for (int i = 0; i < n; i++) { const double v = nd(); s += v; s2 += v * v; }
    const double mean = s / n, var = s2 / n - mean * mean;
    CHECK(std::fabs(mean) < 2e-3 && std::fabs(var - 1) < 5e-3, "Gauss: mean %.4f variance %.4f", mean, var);
    printf("normal numbers (polar method): mean %.4f variance %.4f over %d draws\n", mean, var, n);
  }
  // ---- the AVX-512 kernels are the same computation as the scalar definitions: bit for bit
#ifdef SWARM_ACT_AVX512
  {
    const size_t N = 8000000; std::vector<float> x(N), a(N), b(N);
    for (size_t i = 0; i < N; i++) x[i] = i < N / 4 ? rand_float_bits(g) : i < N / 2 ? fm::u2f(0x3F800000u + (uint32_t)(g() % 0x1000000u)) * ((g() & 1) ? 1.f : -1.f) : (float)((double)(int64_t)(g() % 400000001ull) / 1e6 - 200.0);
    const float special[] = {0.f, -0.f, INFINITY, -INFINITY, NAN, 88.3762626647949f, -88.3762626647949f, 87.33654f, -87.33654f, 1e-45f, -1e-45f, 1e38f, -1e38f, 0.5f, 1.f, -1.f};
    for (size_t i = 0; i < sizeof special / sizeof *special; i++) x[i] = special[i];
    struct Case { const char* name; __m512 (*vec)(__m512); float (*sca)(float); };
    const Case cases[] = {{"exp", act::exp_ps, fm::exp}, {"tanh", act::tanh_ps, fm::tanh}, {"gelu", act::gelu_ps, act::gelu1}, {"gelu'", act::gelu_grad_ps, act::gelu_grad1}};
    for (const Case& c : cases) {
      for (size_t i = 0; i < N; i += 16) _mm512_storeu_ps(&a[i], c.vec(_mm512_loadu_ps(&x[i])));
      for (size_t i = 0; i < N; i++) b[i] = c.sca(x[i]);
      size_t bad = 0; for (size_t i = 0; i < N; i++) if (!same_float(a[i], b[i])) { if (bad++ < 5) printf("  %s(%a): AVX-512 %a, scalar %a\n", c.name, x[i], a[i], b[i]); }
      CHECK(bad == 0, "%s: the AVX-512 code and the scalar code differ in %zu of %zu inputs", c.name, bad, N);
    }
    for (int rep = 0; rep < 200000; rep++) {                // the 16-lane tree
      alignas(64) float v[16]; for (auto& e : v) e = rand_float_bits(g) * ((rep & 1) ? 1.f : 1e-20f); for (auto& e : v) if (!std::isfinite(e)) e = 1.5f;
      const float t0 = fm::tree16(v), t1 = fm::tree16_ps(_mm512_load_ps(v)); CHECK(same_float(t0, t1), "tree16: %a (scalar) vs %a (vector)", t0, t1);
    }
    printf("AVX-512 == scalar, bit for bit, over %zu inputs each: exp, tanh, gelu, gelu'; and the 16-lane tree\n", N);
  }
#else
  puts("AVX-512 == scalar: not compiled in (this build has no AVX-512): the scalar definitions are what runs");
#endif
  // ---- the sum in one order: dot16 is 16 lanes, each lane an fma chain, then the tree
  {
    for (int n : {1, 5, 12, 15, 16, 17, 31, 32, 48, 64, 100, 128, 129}) {
      std::vector<float> a(n), b(n); for (int i = 0; i < n; i++) { a[i] = (float)((int)(g() % 2001) - 1000) / 64.f; b[i] = (float)((int)(g() % 2001) - 1000) / 64.f * 1e-3f; }
      float acc[16] = {}; for (int i = 0; i < n; i++) acc[i % 16] = i < 16 ? a[i] * b[i] : fm::fma(a[i], b[i], acc[i % 16]);
      CHECK(same_float(fm::dot16(a.data(), b.data(), n), fm::tree16(acc)), "dot16 n=%d", n);
    }
    puts("dot16: 16 lanes, each lane's terms in order (the first by a plain multiply, the rest by fma), added by the fixed tree");
  }
  // ---- a fixed sweep through every function: the hash is the same on every machine and every compiler
  {
    uint64_t h = 14695981039346656037ull; std::mt19937_64 r(42);
    for (int i = 0; i < 100000; i++) {
      const float x = (float)((int64_t)(r() % 20000001ull) - 10000000) / 100000.f;           // [-100, 100]
      const float y = (float)(r() % 1000000007ull + 1) * 1e-3f;                              // [1e-3, 1e6]
      mix(h, bits(fm::exp(x))); mix(h, bits(fm::tanh(x * 0.2f))); mix(h, bits(fm::log(y))); mix(h, bits(fm::cos_pos(std::fabs(x) * 0.04f)));
      mix(h, bits(act::gelu1(x * 0.1f))); mix(h, bits(act::gelu_grad1(x * 0.1f)));
      mix(h, bits(fm::fma(x, y, x - y)));
    }
    for (int n : {1, 2, 3, 10, 100, 1000, 12345}) mix(h, bits((float)fm::pow_int(0.95, n)));
    std::mt19937_64 rg(fm::hash_name("l0.wqkv")); fm::Gauss nd(rg); for (int i = 0; i < 1000; i++) mix(h, bits(nd()));
    mix(h, (uint32_t)fm::hash_name("tok_emb")); mix(h, (uint32_t)(fm::hash_name("tok_emb") >> 32));
    float v[16]; for (int i = 0; i < 16; i++) v[i] = (float)((int)(r() % 2001) - 1000) * 0.0173f; mix(h, bits(fm::tree16(v)));
    printf("fingerprint of the sweep: %016llx\n", (unsigned long long)h);
    const uint64_t kExpected = 0x1a2f801f8682eaafull;   // the reference: identical in every build tried (tests/portable_demo.sh) - change it only together with a new numerics version
    CHECK(h == kExpected, "the sweep hashes to %016llx, expected %016llx: the arithmetic differs from the reference (a build that fuses multiply-adds, a libm in the path, a different rounding mode?)", (unsigned long long)h, (unsigned long long)kExpected);
  }
  // ---- the startup self-test (numerics.hpp) agrees with the reference: a stale constant is caught here, before a release
  {
    const uint64_t fp = numerics_fingerprint();
    { const uint64_t fl = numerics_fingerprint_llama(); printf("llama fingerprint %016llx\n", (unsigned long long)fl); CHECK(fl == kNumericsFingerprintLlama, "the self-test of the Llama-style blocks hashes to %016llx but numerics.hpp says %016llx", (unsigned long long)fl, (unsigned long long)kNumericsFingerprintLlama); }
    { const uint64_t fo = numerics_fingerprint_moe(); printf("moe fingerprint %016llx\n", (unsigned long long)fo); CHECK(fo == kNumericsFingerprintMoe, "the self-test of the mixture of experts hashes to %016llx but numerics.hpp says %016llx", (unsigned long long)fo, (unsigned long long)kNumericsFingerprintMoe); }
    CHECK(fp == kNumericsFingerprint, "the arithmetic self-test hashes to %016llx but numerics.hpp says %016llx: if the arithmetic was changed on purpose, take the next kNumericsVersion and put this hash in kNumericsFingerprint (and kExpected above); if not, this build computes something else",
          (unsigned long long)fp, (unsigned long long)kNumericsFingerprint);
    CHECK(numerics_verified() && numerics_class() == kNumericsVersion, "numerics_class() is '%s'", numerics_class().c_str());
    printf("self-test of numerics.hpp: %016llx = the reference, this build is of class %s\n", (unsigned long long)fp, numerics_class().c_str());
  }
  puts("all fmath tests passed");
  return 0;
}
