// Logs that do not grow for ever (docs/DESIGN.md, "Running for weeks"). Two files of the program are written by another process that holds them open in append mode - the node's whole output under
// `synczero service` (service.log) and the trainer's log (trainer.log) - so they cannot be renamed under it: the file is COPIED to NAME.1 (the older ones move on: .1 -> .2 -> ...) and then TRUNCATED in
// place; a writer that appends goes on at the start of the shortened file. A few lines written between the copy and the truncation are lost; nothing else is. The size limit is SYNCZERO_LOG_MAX (default 64M), the
// number of old files SYNCZERO_LOG_KEEP (default 3), so a log takes at most (KEEP + 1) x MAX of disk.
#pragma once
#include <algorithm>
#include <vector>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace swarm::logrotate {
namespace fs = std::filesystem;

inline uint64_t max_bytes() { const char* e = getenv("SYNCZERO_LOG_MAX"); if (!e || !*e) return 64ull << 20; char* end = nullptr; double v = strtod(e, &end); if (end && (*end == 'K' || *end == 'k')) v *= 1e3; else if (end && (*end == 'M' || *end == 'm')) v *= 1e6; else if (end && (*end == 'G' || *end == 'g')) v *= 1e9; return v >= 100 ? (uint64_t)v : (64ull << 20); }
inline int keep() { const char* e = getenv("SYNCZERO_LOG_KEEP"); const int k = e ? atoi(e) : 3; return k < 1 ? 1 : k > 20 ? 20 : k; }

inline bool truncate_in_place(const std::string& path) {
#ifdef _WIN32
  HANDLE h = CreateFileA(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr); if (h == INVALID_HANDLE_VALUE) return false;
  const bool ok = SetFilePointer(h, 0, nullptr, FILE_BEGIN) == 0 && SetEndOfFile(h); CloseHandle(h); return ok;
#else
  return ::truncate(path.c_str(), 0) == 0;
#endif
}
// Rotates `path` if it is longer than `limit` bytes. Returns true if it did.
inline bool rotate_if_big(const std::string& path, uint64_t limit = max_bytes(), int keep_n = keep()) {
  std::error_code ec; if (!fs::exists(path, ec)) return false; const uint64_t sz = fs::file_size(path, ec); if (ec || sz <= limit) return false;
  fs::remove(path + "." + std::to_string(keep_n), ec);
  for (int i = keep_n - 1; i >= 1; i--) if (fs::exists(path + "." + std::to_string(i), ec)) fs::rename(path + "." + std::to_string(i), path + "." + std::to_string(i + 1), ec);
  { std::ifstream in(path, std::ios::binary); std::ofstream out(path + ".1", std::ios::binary | std::ios::trunc); if (!in || !out) return false; out << in.rdbuf(); }
  return truncate_in_place(path);
}
// Files of a directory that a program wrote and nobody reads any more: of those matching `prefix` and `suffix`, all but the newest `keep_n` are removed (the ones in `except` are never removed).
inline int prune_old(const std::string& dir, const std::string& prefix, const std::string& suffix, int keep_n, const std::string& except = "") {
  std::error_code ec; std::vector<std::pair<fs::file_time_type, fs::path>> v;
  for (auto& e : fs::directory_iterator(dir, ec)) { const std::string n = e.path().filename().string(); if (e.is_regular_file(ec) && n.rfind(prefix, 0) == 0 && n.size() >= suffix.size() && n.compare(n.size() - suffix.size(), suffix.size(), suffix) == 0 && e.path().string() != except) v.push_back({fs::last_write_time(e.path(), ec), e.path()}); }
  std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.first > b.first; }); int gone = 0;
  for (size_t i = (size_t)keep_n; i < v.size(); i++) { std::error_code r; if (fs::remove(v[i].second, r)) gone++; }
  return gone;
}

}  // namespace swarm::logrotate
