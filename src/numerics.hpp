// Which arithmetic does this build do? (docs/DESIGN.md, "Releases and portable numerics")
//
// The project's promise is that every node of a swarm computes the SAME BITS: replicas of a shard stay identical, and distributed training equals single-process training. That holds
// between builds that do the same arithmetic - and measured, it does NOT hold between builds of the same source for different instruction sets or compilers: 60 steps of the same training run
// end in four different weights with the AVX-512 build, the same build forced scalar, an AVX2 build and an SSE4 build, and in a fifth with GCC (the compiler may fuse multiply-adds and
// reassociate sums differently: -ffast-math). So a swarm belongs to ONE class of build: every node says its class with its heartbeat, the leader remembers the swarm's (the first node's) and
// refuses a node of another class with a message that says which build to use. Release binaries of one version all come out of one recipe, so they are one class; a build made with
// -march=native on a machine of your own is another. (Making the arithmetic independent of the instruction set, so that any machines can be mixed, is a roadmap item.)
#pragma once
#include <cstdlib>
#include <string>

#ifndef SWARMLLM_VERSION
#define SWARMLLM_VERSION "dev"
#endif

namespace swarm {

inline std::string numerics_class() {
  if (const char* e = getenv("SWARMLLM_NUMERICS_CLASS")) if (*e) return e;   // (for tests: pretend to be a build of another class)
  std::string c;
#if defined(__clang__)
  c = "clang" + std::to_string(__clang_major__);
#elif defined(__GNUC__)
  c = "gcc" + std::to_string(__GNUC__);
#else
  c = "cc";
#endif
#if defined(__x86_64__) || defined(_M_X64)
  c += "-x86_64";
#  if defined(__AVX512F__)
  c += "-avx512";
#  elif defined(__AVX2__)
  c += "-avx2";
#  elif defined(__AVX__)
  c += "-avx";
#  elif defined(__SSE4_2__)
  c += "-sse42";
#  else
  c += "-sse2";
#  endif
#elif defined(__aarch64__) || defined(_M_ARM64)
  c += "-arm64";
#else
  c += "-other";
#endif
#if defined(__FMA__) || defined(__ARM_FEATURE_FMA)
  c += "-fma";
#endif
#if defined(SWARM_FORCE_SCALAR)
  c += "-scalar";
#endif
  return c;
}

}  // namespace swarm
