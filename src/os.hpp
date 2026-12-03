// The operating system, in one place (docs/DESIGN.md, "Windows"). Everything the program asks of the OS that Linux and Windows do differently sits here; on Linux each function is the POSIX call it
// always was, on Windows the native equivalent. The rest of the program is written once. Stage by stage: random bytes, files (size, resize, sync, positional I/O, memory mapping), aligned memory.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#include <fcntl.h>
#include <io.h>
#include <malloc.h>
#include <process.h>
#include <sys/stat.h>
#include <sys/types.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifdef _WIN32
#define getpid _getpid   // (the tests and a few messages use the POSIX name)
#endif
namespace swarm::os {

#ifdef _WIN32
// Files are bytes: no translation of line ends (the program writes the same files on every system, and hashes some of them).
inline int init_once() { _set_fmode(_O_BINARY); _setmode(_fileno(stdin), _O_BINARY); _setmode(_fileno(stdout), _O_BINARY); _setmode(_fileno(stderr), _O_BINARY); SetConsoleOutputCP(CP_UTF8); return 1; }
inline const int initialized = init_once();   // (an inline variable: initialized once, before main, in whichever program includes this header)

inline bool random_bytes(void* p, size_t n) { return BCryptGenRandom(nullptr, (PUCHAR)p, (ULONG)n, BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0; }
inline uint64_t file_size(int fd) { return (uint64_t)_filelengthi64(fd); }
inline bool resize_file(int fd, uint64_t n) { return _chsize_s(fd, (__int64)n) == 0; }
inline int sync_fd(int fd) { return _commit(fd); }
inline long pread_n(int fd, void* b, size_t n, uint64_t off) {   // like pread(2): at an offset, not moving the file position, safe from several threads
  OVERLAPPED o{}; o.Offset = (DWORD)(off & 0xffffffffu); o.OffsetHigh = (DWORD)(off >> 32); DWORD got = 0;
  if (!ReadFile((HANDLE)_get_osfhandle(fd), b, (DWORD)n, &got, &o)) return GetLastError() == ERROR_HANDLE_EOF ? 0 : -1; return (long)got;
}
inline long pwrite_n(int fd, const void* b, size_t n, uint64_t off) {
  OVERLAPPED o{}; o.Offset = (DWORD)(off & 0xffffffffu); o.OffsetHigh = (DWORD)(off >> 32); DWORD put = 0;
  if (!WriteFile((HANDLE)_get_osfhandle(fd), b, (DWORD)n, &put, &o)) return -1; return (long)put;
}
inline void* alloc_aligned(size_t align, size_t n) { return _aligned_malloc(n, align); }
inline void free_aligned(void* p) { _aligned_free(p); }
// A file mapped into memory, shared: what is written to the memory is written to the file.
inline uint8_t* map_file(int fd, size_t size, bool writable, void** handle) {
  (void)size; HANDLE m = CreateFileMappingA((HANDLE)_get_osfhandle(fd), nullptr, writable ? PAGE_READWRITE : PAGE_READONLY, 0, 0, nullptr); if (!m) return nullptr;
  void* p = MapViewOfFile(m, writable ? FILE_MAP_WRITE : FILE_MAP_READ, 0, 0, 0); if (!p) { CloseHandle(m); return nullptr; } *handle = m; return (uint8_t*)p;
}
inline void sync_range(uint8_t* p, size_t n, bool) { FlushViewOfFile(p, n); }
inline void unmap(uint8_t* base, size_t, void* handle) { FlushViewOfFile(base, 0); UnmapViewOfFile(base); CloseHandle((HANDLE)handle); }
inline void advise_willneed(uint8_t*, size_t) {}
inline void advise_dontneed(uint8_t*, size_t) {}
inline void drop_file_cache(int) {}
#else
inline bool random_bytes(void* p, size_t n) { FILE* f = fopen("/dev/urandom", "rb"); const size_t got = f ? fread(p, 1, n, f) : 0; if (f) fclose(f); return got == n; }
inline uint64_t file_size(int fd) { struct stat st; return fstat(fd, &st) == 0 ? (uint64_t)st.st_size : 0; }
inline bool resize_file(int fd, uint64_t n) { return ftruncate(fd, (off_t)n) == 0; }
inline int sync_fd(int fd) { return fsync(fd); }
inline long pread_n(int fd, void* b, size_t n, uint64_t off) { return (long)pread(fd, b, n, (off_t)off); }
inline long pwrite_n(int fd, const void* b, size_t n, uint64_t off) { return (long)pwrite(fd, b, n, (off_t)off); }
inline void* alloc_aligned(size_t align, size_t n) { void* p = nullptr; return posix_memalign(&p, align, n) == 0 ? p : nullptr; }
inline void free_aligned(void* p) { free(p); }
inline uint8_t* map_file(int fd, size_t size, bool writable, void** handle) {
  (void)handle; void* p = mmap(nullptr, size, writable ? PROT_READ | PROT_WRITE : PROT_READ, MAP_SHARED, fd, 0); return p == MAP_FAILED ? nullptr : (uint8_t*)p;
}
inline void sync_range(uint8_t* p, size_t n, bool wait) { msync(p, n, wait ? MS_SYNC : MS_ASYNC); }
inline void unmap(uint8_t* base, size_t size, void*) { msync(base, size, MS_SYNC); munmap(base, size); }
inline void advise_willneed(uint8_t* p, size_t n) { madvise(p, n, MADV_WILLNEED); }
inline void advise_dontneed(uint8_t* p, size_t n) { madvise(p, n, MADV_DONTNEED); }
inline void drop_file_cache(int fd) { posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); }
#endif

}  // namespace swarm::os
