/* swarmllm.exe for Windows: ONE file. It holds the three builds of the program - AVX-512, AVX2 + FMA, any x86-64; they all compute exactly the same bits (src/fmath.hpp) - and starts the one that
 * suits this CPU: it unpacks it once into %LOCALAPPDATA%\swarmllm\bin and runs it with the same arguments, the same console and the same exit code. SWARMLLM_BUILD=avx512|avx2|baseline picks a
 * build by hand. Plain C, nothing but Windows' own libraries. BLOB_DIR (a -D of the build) is the folder with the three swarmllm-<build>.exe files that are put into this one. */
#include <windows.h>
#include <cpuid.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EMBED(name, file)                                                                                                                                                   \
  __asm__(".section .rdata,\"dr\"\n.balign 16\n.global " #name "_start\n" #name "_start:\n.incbin \"" BLOB_DIR "/" file "\"\n.global " #name "_end\n" #name "_end:\n.byte 0\n.text\n"); \
  extern const unsigned char name##_start[], name##_end[];
EMBED(avx512, "swarmllm-avx512.exe")
EMBED(avx2, "swarmllm-avx2.exe")
EMBED(baseline, "swarmllm-baseline.exe")

static unsigned long long xcr0(void) { unsigned lo, hi; __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0)); return ((unsigned long long)hi << 32) | lo; }
/* 0: any x86-64; 1: AVX2 level (x86-64-v3); 2: AVX-512 level (x86-64-v4) - and the OS saves the registers (the same tests as tools/launcher.c) */
static int cpu_level(void) {
  unsigned a, b, c, d;
  if (__get_cpuid_max(0, 0) < 7) return 0;
  __cpuid(1, a, b, c, d);
  const unsigned need1 = (1u << 12) | (1u << 22) | (1u << 27) | (1u << 28) | (1u << 29);
  if ((c & need1) != need1) return 0;
  if ((xcr0() & 6) != 6) return 0;
  __cpuid_count(7, 0, a, b, c, d);
  const unsigned need7 = (1u << 3) | (1u << 5) | (1u << 8);
  if ((b & need7) != need7) return 0;
  __cpuid(0x80000001u, a, b, c, d);
  if (!(c & (1u << 5))) return 0;
  __cpuid_count(7, 0, a, b, c, d);
  const unsigned need512 = (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);
  if ((b & need512) == need512 && (xcr0() & 0xE6) == 0xE6) return 2;
  return 1;
}
static unsigned long long fnv1a(const unsigned char* p, size_t n) { unsigned long long h = 1469598103934665603ull; for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ull; } return h; }

/* the command line after the program's own name (the rest of GetCommandLineW, as it was typed) */
static const wchar_t* rest_of_command_line(void) {
  const wchar_t* p = GetCommandLineW();
  if (*p == L'"') { p++; while (*p && *p != L'"') p++; if (*p) p++; } else { while (*p && *p != L' ' && *p != L'\t') p++; }
  return p;
}

int main(void) {
  struct { const char* name; const unsigned char *s, *e; } builds[3] = {{"avx512", avx512_start, avx512_end}, {"avx2", avx2_start, avx2_end}, {"baseline", baseline_start, baseline_end}};
  int level = cpu_level(); char want[32]; DWORD got = GetEnvironmentVariableA("SWARMLLM_BUILD", want, sizeof want);
  if (got > 0 && got < sizeof want) level = !strcmp(want, "avx512") ? 2 : !strcmp(want, "avx2") ? 1 : 0;
  int pick = level >= 2 ? 0 : level == 1 ? 1 : 2;
  const size_t size = (size_t)(builds[pick].e - builds[pick].s);
  char base[MAX_PATH]; DWORD n = GetEnvironmentVariableA("LOCALAPPDATA", base, sizeof base);
  if (n == 0 || n >= sizeof base) { n = GetTempPathA(sizeof base, base); if (n == 0 || n >= sizeof base) { fprintf(stderr, "swarmllm: no place to unpack the program (LOCALAPPDATA)\n"); return 127; } }
  char self[MAX_PATH]; DWORD sn = GetModuleFileNameA(NULL, self, sizeof self);   /* (taken now: after an update this file is renamed) */
  if (sn > 0 && sn < sizeof self) SetEnvironmentVariableA("SWARMLLM_LAUNCHER", self);   /* the build tells the node where the installed swarmllm.exe is: that is what an update replaces */
  char dir[MAX_PATH], path[MAX_PATH], tmp[MAX_PATH];
  snprintf(dir, sizeof dir, "%s\\swarmllm", base); CreateDirectoryA(dir, NULL); snprintf(dir, sizeof dir, "%s\\swarmllm\\bin", base); CreateDirectoryA(dir, NULL);
  snprintf(path, sizeof path, "%s\\swarmllm-%s-%016llx.exe", dir, builds[pick].name, fnv1a(builds[pick].s, size));
  WIN32_FILE_ATTRIBUTE_DATA fa; int have = GetFileAttributesExA(path, GetFileExInfoStandard, &fa) && fa.nFileSizeHigh == 0 && fa.nFileSizeLow == (DWORD)size;
  if (!have) {   /* unpack: to a temporary name first, then the name it will keep (two programs may start together) */
    snprintf(tmp, sizeof tmp, "%s.%lu.tmp", path, GetCurrentProcessId());
    HANDLE f = CreateFileA(tmp, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (f == INVALID_HANDLE_VALUE) { fprintf(stderr, "swarmllm: cannot write %s\n", tmp); return 127; }
    DWORD put = 0; BOOL ok = WriteFile(f, builds[pick].s, (DWORD)size, &put, NULL) && put == (DWORD)size; CloseHandle(f);
    if (!ok || !MoveFileExA(tmp, path, MOVEFILE_REPLACE_EXISTING)) { if (!ok || GetFileAttributesA(path) == INVALID_FILE_ATTRIBUTES) { fprintf(stderr, "swarmllm: cannot unpack the program to %s\n", path); DeleteFileA(tmp); return 127; } DeleteFileA(tmp); }
  }
  /* the child ends with this process (closing the window ends the whole node), and Ctrl+C is the child's to handle: this one only waits */
  HANDLE job = CreateJobObjectA(NULL, NULL);
  if (job) { JOBOBJECT_EXTENDED_LIMIT_INFORMATION li; memset(&li, 0, sizeof li); li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE; SetInformationJobObject(job, JobObjectExtendedLimitInformation, &li, sizeof li); }
  SetConsoleCtrlHandler(NULL, TRUE);
  wchar_t wpath[MAX_PATH]; MultiByteToWideChar(CP_ACP, 0, path, -1, wpath, MAX_PATH);
  const wchar_t* rest = rest_of_command_line(); size_t len = wcslen(wpath) + wcslen(rest) + 8; wchar_t* cmd = (wchar_t*)malloc(len * sizeof(wchar_t));
  if (!cmd) return 127;
  swprintf(cmd, len, L"\"%ls\"%ls", wpath, rest);
  STARTUPINFOW si; PROCESS_INFORMATION pi; memset(&si, 0, sizeof si); si.cb = sizeof si; memset(&pi, 0, sizeof pi);
  si.dwFlags = STARTF_USESTDHANDLES; si.hStdInput = GetStdHandle(STD_INPUT_HANDLE); si.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE); si.hStdError = GetStdHandle(STD_ERROR_HANDLE);   /* (the program gets the very handles this one got: a pipe or a file, not just the console) */
  if (!CreateProcessW(wpath, cmd, NULL, NULL, TRUE, CREATE_SUSPENDED, NULL, NULL, &si, &pi)) { fprintf(stderr, "swarmllm: cannot start %s (error %lu)\n", path, GetLastError()); return 127; }
  if (job) AssignProcessToJobObject(job, pi.hProcess);
  ResumeThread(pi.hThread); CloseHandle(pi.hThread);
  WaitForSingleObject(pi.hProcess, INFINITE); DWORD code = 1; GetExitCodeProcess(pi.hProcess, &code); CloseHandle(pi.hProcess);
  if (code == 75 && sn > 0 && sn < sizeof self) {   /* the node installed an update (src/update.hpp: kRestartExit): the swarmllm.exe on disk is the new one now; run it with the same arguments */
    if (job) CloseHandle(job);
    SetEnvironmentVariableA("SWARMLLM_AFTER_UPDATE", "1");
    wchar_t wself[MAX_PATH]; MultiByteToWideChar(CP_ACP, 0, self, -1, wself, MAX_PATH);
    size_t l2 = wcslen(wself) + wcslen(rest) + 8; wchar_t* cmd2 = (wchar_t*)malloc(l2 * sizeof(wchar_t)); if (!cmd2) return 127;
    swprintf(cmd2, l2, L"\"%ls\"%ls", wself, rest);
    STARTUPINFOW s2; PROCESS_INFORMATION p2; memset(&s2, 0, sizeof s2); s2.cb = sizeof s2; memset(&p2, 0, sizeof p2); s2.dwFlags = STARTF_USESTDHANDLES; s2.hStdInput = GetStdHandle(STD_INPUT_HANDLE); s2.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE); s2.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    if (!CreateProcessW(wself, cmd2, NULL, NULL, TRUE, 0, NULL, NULL, &s2, &p2)) { fprintf(stderr, "swarmllm: cannot start the updated program %s (error %lu)\n", self, GetLastError()); return 127; }
    CloseHandle(p2.hThread); WaitForSingleObject(p2.hProcess, INFINITE); code = 1; GetExitCodeProcess(p2.hProcess, &code);
  }
  return (int)code;
}
