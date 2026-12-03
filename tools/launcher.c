/* synczero: the file you run. It looks at this machine's CPU and starts the build of the program that suits it best - AVX-512, AVX2 + FMA, or any x86-64 - which sits next to it in
 * libexec/. Every one of those builds computes exactly the same bits (src/fmath.hpp, tests/portable_demo.sh), so the choice is about speed only: machines with different CPUs take
 * part in one swarm as equals. SYNCZERO_BUILD=avx512|avx2|baseline picks a build by hand (to try or to compare). Plain C, no libraries but libc: it runs on any Linux. */
#if defined(__x86_64__)
#include <cpuid.h>
#endif
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__x86_64__)
static unsigned long long xcr0(void) { unsigned lo, hi; __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0)); return ((unsigned long long)hi << 32) | lo; }
/* 0: any x86-64; 1: AVX2 level (x86-64-v3: AVX2 FMA BMI1 BMI2 F16C LZCNT MOVBE, and the OS saves the YMM registers); 2: AVX-512 level (x86-64-v4: F DQ CD BW VL, and the OS saves ZMM) */
static int cpu_level(void) {
  unsigned a, b, c, d;
  if (__get_cpuid_max(0, 0) < 7) return 0;
  __cpuid(1, a, b, c, d);
  const unsigned need1 = (1u << 12) | (1u << 22) | (1u << 27) | (1u << 28) | (1u << 29);   /* FMA MOVBE OSXSAVE AVX F16C */
  if ((c & need1) != need1) return 0;
  if ((xcr0() & 6) != 6) return 0;
  __cpuid_count(7, 0, a, b, c, d);
  const unsigned need7 = (1u << 3) | (1u << 5) | (1u << 8);                                /* BMI1 AVX2 BMI2 */
  if ((b & need7) != need7) return 0;
  __cpuid(0x80000001u, a, b, c, d);
  if (!(c & (1u << 5))) return 0;                                                          /* LZCNT */
  __cpuid_count(7, 0, a, b, c, d);
  const unsigned need512 = (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31); /* F DQ CD BW VL */
  if ((b & need512) == need512 && (xcr0() & 0xE6) == 0xE6) return 2;
  return 1;
}
#endif

int main(int argc, char** argv) {
  (void)argc;
  char self[PATH_MAX]; ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1);
  if (n <= 0) { fprintf(stderr, "synczero: cannot find where it is installed (/proc/self/exe)\n"); return 127; }
  self[n] = 0; char* slash = strrchr(self, '/'); if (slash) *slash = 0; else strcpy(self, ".");
  const char* want = getenv("SYNCZERO_BUILD");
  const char* order[3]; int k = 0;
#if defined(__x86_64__)
  int level = cpu_level();
  if (want && *want) { level = !strcmp(want, "avx512") ? 2 : !strcmp(want, "avx2") ? 1 : 0; }
  if (level >= 2) order[k++] = "avx512";
  if (level >= 1) order[k++] = "avx2";
  order[k++] = "baseline";
#else
  (void)want; order[k++] = "baseline";
#endif
  for (int i = 0; i < k; i++) {
    char path[PATH_MAX + 64]; snprintf(path, sizeof path, "%s/libexec/synczero-%s", self, order[i]);
    if (access(path, X_OK) != 0) continue;
    execv(path, argv);                                  /* (only returns if this build cannot be run: the next one down is tried) */
  }
  fprintf(stderr, "synczero: no build of the program found next to %s/synczero (expected libexec/synczero-baseline). Is the folder complete?\n", self);
  return 127;
}
