// Software updates (docs/DESIGN.md, "Updates"): nodes of a swarm run the release the OWNER has put into the swarm, and install a newer one by themselves.
//
// The owner signs a small manifest (version, platform, arithmetic class, size, SHA-512 of the package) with the owner key and puts it, with the package, into the swarm (`swarmllm release push`).
// The leader keeps the manifest in the replicated state and the package in master-state/update.pkg. A node learns of it with its heartbeat, fetches the package from the leader, checks the
// signature (against the owner key it has PINNED the first time it saw one) and the hash, and - when the leader says it is its turn (one node at a time, the node that hosts the leader last) -
// unpacks it next to the installed program, checks that the new program starts and computes the same arithmetic class, swaps the folders and starts itself again from the new program.
// Nothing here trusts GitHub: the code that is run was signed by the owner key, whatever way it got to the owner's machine. A program that is not a release install (a build in a source
// tree) never updates itself. An update that changes the arithmetic class is never installed by itself (the swarm would split in two classes): it waits for the owner.
#pragma once
#include "os.hpp"
#ifndef _WIN32
#include <sys/file.h>
#include <sys/wait.h>
#endif
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "crypto.hpp"

namespace swarm::update {
namespace fs = std::filesystem;

#ifndef SWARMLLM_VERSION
#define SWARMLLM_VERSION "dev"
#endif
inline std::string running_version() { static const char* volatile v = SWARMLLM_VERSION; return v; }   // (a pointer read at run time: the text stays one string in the program, which the update test patches in a copy)
inline std::string platform_name() {
#if defined(__x86_64__)
  return "linux-x86_64";
#elif defined(__aarch64__)
  return "linux-arm64";
#else
  return "unknown";
#endif
}

// "v0.1.10" > "v0.1.9": the numbers in the version, compared one by one (a letter or a suffix is ignored). Non-numeric versions ("dev") are older than everything.
inline std::vector<long> version_numbers(const std::string& v) {
  std::vector<long> out; long cur = -1; size_t i0 = 0; while (i0 < v.size() && !(v[i0] >= '0' && v[i0] <= '9')) i0++;   // (a leading "v")
  if (i0 == v.size()) return out;
  for (char c : v.substr(i0)) { if (c >= '0' && c <= '9') cur = (cur < 0 ? 0 : cur) * 10 + (c - '0'); else { if (cur >= 0) out.push_back(cur); cur = -1; if (c != '.') break; } }
  if (cur >= 0) out.push_back(cur);
  return out;
}
inline bool version_newer(const std::string& candidate, const std::string& than) {   // is `candidate` a later release than `than`?
  const auto a = version_numbers(candidate), b = version_numbers(than);
  if (a.empty()) return false; if (b.empty()) return true;
  for (size_t i = 0; i < std::max(a.size(), b.size()); i++) { const long x = i < a.size() ? a[i] : 0, y = i < b.size() ? b[i] : 0; if (x != y) return x > y; }
  return false;
}
inline bool safe_word(const std::string& s, size_t max = 40) {   // what may appear in a manifest field (it goes into a line of text and into a signed text)
  if (s.empty() || s.size() > max) return false;
  for (char c : s) if (!(isalnum((unsigned char)c) || c == '.' || c == '-' || c == '_')) return false;
  return true;
}

struct Manifest {
  std::string version, platform, numerics, sha512, sig;   // sig: 64 bytes of Ed25519, hex
  size_t size = 0;
  bool empty() const { return version.empty(); }
  std::string signed_text() const { return "swarmllm-update-v1\nversion=" + version + "\nplatform=" + platform + "\nnumerics=" + numerics + "\nsize=" + std::to_string(size) + "\nsha512=" + sha512 + "\n"; }
  std::string line() const { return "update " + version + " " + platform + " " + numerics + " " + std::to_string(size) + " " + sha512 + " " + sig; }   // the line in the replicated state
  bool well_formed() const {
    return safe_word(version) && safe_word(platform) && safe_word(numerics) && size > 0 && size < (256u << 20) && sha512.size() == 128 && sig.size() == 128
           && std::all_of(sha512.begin(), sha512.end(), [](char c) { return isxdigit((unsigned char)c); }) && std::all_of(sig.begin(), sig.end(), [](char c) { return isxdigit((unsigned char)c); });
  }
  static bool parse_line(const std::string& l, Manifest& m) {   // "update <version> <platform> <numerics> <size> <sha512> <sig>"
    std::istringstream is(l); std::string tag; Manifest t; if (!(is >> tag >> t.version >> t.platform >> t.numerics >> t.size >> t.sha512 >> t.sig) || tag != "update" || !t.well_formed()) return false;
    m = t; return true;
  }
  bool verify(const std::string& owner_pk_hex) const {   // signed by this key?
    uint8_t pk[32], sg[64]; if (!well_formed() || !crypto::unhex(owner_pk_hex, pk, 32) || !crypto::unhex(sig, sg, 64)) return false;
    const std::string t = signed_text(); return crypto::ed25519_verify(pk, (const uint8_t*)t.data(), t.size(), sg);
  }
  static Manifest make(const crypto::KeyPair& owner, const std::string& version, const std::string& platform, const std::string& numerics, const std::string& package) {
    Manifest m; m.version = version; m.platform = platform; m.numerics = numerics; m.size = package.size(); m.sha512 = crypto::sha512_hex(package);
    const std::string t = m.signed_text(); uint8_t sg[64]; crypto::ed25519_sign(owner.seed, owner.pk, (const uint8_t*)t.data(), t.size(), sg); m.sig = crypto::hex(sg, 64); return m;
  }
  bool matches(const std::string& package) const { return package.size() == size && crypto::sha512_hex(package) == sha512; }
};

inline std::vector<std::string>& saved_args() { static std::vector<std::string> a; return a; }   // argv of this process, to start the same command again
inline void remember_args(int argc, char** argv) { saved_args().assign(argv, argv + argc); }
#ifdef _WIN32
// Self-update on Windows comes later (a running program cannot be replaced there; the folder swap is done by renaming, which Windows allows for a running executable).
inline std::string install_root() { return ""; }
inline bool run(const std::vector<std::string>&, std::string* = nullptr) { return false; }
inline bool install(const std::string&, const Manifest&, const std::string&, std::string& err) { err = "automatic updates are not available on Windows yet"; return false; }
[[noreturn]] inline void restart(const std::string&) { _exit(1); }
#else
// ---- the installed program ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
// A release install is a folder with `swarmllm` (the launcher), `libexec/` and START-HERE.txt; the running build is libexec/swarmllm-<cpu>, or - one build only - swarmllm itself.
// Computed once at the start: after an update has swapped the folders, /proc/self/exe of a node that has not restarted yet points into the OLD folder.
inline std::string install_root() {
  std::error_code ec; const fs::path exe = fs::read_symlink("/proc/self/exe", ec); if (ec) return "";
  fs::path dir = exe.parent_path(); if (dir.filename() == "libexec") dir = dir.parent_path();
  if (!fs::exists(dir / "START-HERE.txt", ec) || !fs::exists(dir / "swarmllm", ec)) return "";   // a build in a source tree, a copy of the binary: not a release install
  return dir.string();
}

inline bool run(const std::vector<std::string>& argv, std::string* out = nullptr) {   // no shell: fork, exec, wait; true if it exited with 0. out: what it printed
  int pf[2] = {-1, -1}; if (out && pipe(pf) != 0) return false;
  const pid_t pid = fork(); if (pid < 0) return false;
  if (pid == 0) {
    if (out) { dup2(pf[1], 1); dup2(pf[1], 2); close(pf[0]); close(pf[1]); } else { const int nul = open("/dev/null", O_RDWR); dup2(nul, 1); dup2(nul, 2); }
    std::vector<char*> a; for (auto& s : argv) a.push_back(const_cast<char*>(s.c_str())); a.push_back(nullptr); execvp(a[0], a.data()); _exit(127);
  }
  if (out) { close(pf[1]); char b[4096]; ssize_t n; out->clear(); while ((n = read(pf[0], b, sizeof b)) > 0) out->append(b, (size_t)n); close(pf[0]); }
  int st = 0; waitpid(pid, &st, 0); return WIFEXITED(st) && WEXITSTATUS(st) == 0;
}

// Unpacks the package next to `root`, checks the program in it, and swaps the folders. Several nodes of one machine may share a root: the one that gets the lock first does the work, the others
// find the marker file and only start again. err: why not.
inline bool install(const std::string& package_file, const Manifest& m, const std::string& root, std::string& err) {
  std::error_code ec; const std::string tmp = root + ".new", old = root + ".old";
  const int lk = ::open((root + ".update.lock").c_str(), O_CREAT | O_RDWR, 0644); if (lk < 0) { err = "cannot write next to " + root; return false; }
  struct Unlock { int fd; ~Unlock() { flock(fd, LOCK_UN); ::close(fd); } } unlock{lk};
  for (int i = 0; i < 600 && flock(lk, LOCK_EX | LOCK_NB) != 0; i++) usleep(100000);   // (another node of this machine may be installing: wait up to a minute)
  { std::ifstream f(root + "/.installed"); std::string h; if (f >> h && h == m.sha512) return true; }   // already done
  fs::remove_all(tmp, ec); fs::create_directories(tmp, ec); if (ec) { err = "cannot create " + tmp + ": " + ec.message(); return false; }
  if (!run({"tar", "-xzf", package_file, "-C", tmp, "--no-same-owner"})) { err = "cannot unpack the package (is `tar` installed?)"; fs::remove_all(tmp, ec); return false; }
  std::string top; int dirs = 0; for (auto& e : fs::directory_iterator(tmp, ec)) { if (e.is_directory()) { top = e.path().string(); dirs++; } else dirs += 100; }
  if (dirs != 1) { err = "the package does not hold exactly one folder"; fs::remove_all(tmp, ec); return false; }
  if (!fs::exists(top + "/swarmllm") || !fs::exists(top + "/START-HERE.txt")) { err = "the package is not a swarmllm release (swarmllm / START-HERE.txt missing)"; fs::remove_all(tmp, ec); return false; }
  std::string said;   // the new program must start, say the version of the release and compute the arithmetic class the manifest names
  if (!run({top + "/swarmllm", "version"}, &said) || said.find(m.version) == std::string::npos || said.find("arithmetic: " + m.numerics + " (") == std::string::npos) {
    err = "the new program does not start, or does not say what the manifest says (" + m.version + ", " + m.numerics + "): " + said.substr(0, 160); fs::remove_all(tmp, ec); return false; }
  { std::ofstream f(top + "/.installed"); f << m.sha512 << "\n"; }
  fs::remove_all(old, ec);
  os::rename(root, old, ec); if (ec) { err = "cannot move " + root + " aside: " + ec.message(); fs::remove_all(tmp, ec); return false; }
  os::rename(top, root, ec); if (ec) { const std::string why = ec.message(); os::rename(old, root, ec); err = "cannot put the new program in place: " + why; fs::remove_all(tmp, ec); return false; }
  fs::remove_all(tmp, ec); return true;
}

// Starts this command again from the program in `root`. Descriptors are closed first (the node's directory lock and sockets must not be inherited); the caller has stopped the children.
[[noreturn]] inline void restart(const std::string& root) {
  for (int f = 3; f < 4096; f++) close(f);
  std::vector<char*> a; const std::string launcher = root + "/swarmllm"; std::vector<std::string> args = saved_args(); if (args.empty()) args.push_back("swarmllm"); args[0] = launcher;
  for (auto& s : args) a.push_back(const_cast<char*>(s.c_str())); a.push_back(nullptr);
  sigset_t none; sigemptyset(&none); pthread_sigmask(SIG_SETMASK, &none, nullptr);   // (the new process must not inherit blocked stop signals)
  setenv("SWARMLLM_AFTER_UPDATE", "1", 1);   // (the new program looks for the swarm's leader for longer before it would lead the swarm itself: the others may be electing one right now)
  execv(launcher.c_str(), a.data()); _exit(127);
}

#endif

}  // namespace swarm::update
