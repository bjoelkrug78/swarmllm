// GPU kernel of the numerics contract (src/gemm.hpp, docs/DESIGN.md "GPUs"): every element of C[M,N] (+)= A[M,K] * B[K,N] is ONE sequential fma chain over k = 0..K-1, starting from 0 or from the
// old C. One work-item per element, so the order cannot change with the size of the device, and fma() is the correctly rounded fused multiply-add of IEEE 754 - the CPU's bits. The file is valid
// OpenCL C and, with the macros of tests/test_gpu_kernels.cpp, plain C++: the test runs THIS text work-item by work-item and compares with the CPU reference bit for bit. When a driver compiles it,
// contraction and fast math must be OFF (`-cl-opt-disable` is not needed; `-cl-fp32-correctly-rounded-divide-sqrt` and no `-cl-mad-enable`, `-cl-fast-relaxed-math`, `-cl-unsafe-math-optimizations`).
// ta / tb: A is stored [K,M] / B is stored [N,K] (what the backward pass needs); acc: add to C instead of replacing it.
__kernel void sgemm(__global const float* A, __global const float* B, __global float* C, uint M, uint N, uint K, uint ta, uint tb, uint acc) {
  const uint j = (uint)get_global_id(0), i = (uint)get_global_id(1);
  if (i >= M || j >= N) return;
  float s = acc ? C[(size_t)i * N + j] : 0.0f;
  for (uint k = 0; k < K; k++) {
    const float a = ta ? A[(size_t)k * M + i] : A[(size_t)i * K + k];
    const float b = tb ? B[(size_t)j * K + k] : B[(size_t)k * N + j];
    s = fma(a, b, s);
  }
  C[(size_t)i * N + j] = s;
}
