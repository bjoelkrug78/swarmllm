// Software updates (docs/DESIGN.md, "Updates"): nodes of a swarm run the release the OWNER has put into the swarm, and install a newer one by themselves.
//
// The owner signs a small manifest (version, platform, arithmetic class, size, SHA-512 of the package) with the owner key and puts it, with the package, into the swarm (`synczero release push`).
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
#include "formats.hpp"
#include "logrotate.hpp"

namespace swarm::update {
namespace fs = std::filesystem;
constexpr int kRestartExit = 75;   // Windows: the exit code with which a node says to its launcher (synczero.exe) "an update is installed: run the new synczero.exe with the same arguments"

#ifndef SYNCZERO_VERSION
#define SYNCZERO_VERSION "dev"
#endif
inline std::string running_version() { static const char* volatile v = SYNCZERO_VERSION; return v; }   // (a pointer read at run time: the text stays one string in the program, which the update test patches in a copy)
inline std::string platform_name() {
#if defined(_WIN32)
  return "windows-x86_64";
#elif defined(__x86_64__)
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
  std::string signed_text() const { return "synczero-update-v1\nversion=" + version + "\nplatform=" + platform + "\nnumerics=" + numerics + "\nsize=" + std::to_string(size) + "\nsha512=" + sha512 + "\n"; }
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

// ---- after an update: is the new program any good? --------------------------------------------------------------------------------------------------------------------------------------------------
// apply_update writes a probation file next to the node's state (release, hash, how often the new program has started, and - on Windows - which files were swapped); the new program removes it once it
// has been healthy for a while (it hears the leader's heartbeat replies). If it is not healthy in time, or it has been started three times without ever being healthy, the previous program is put
// back, the hash goes to the node's list of bad releases (never tried again here) and the node starts again from the old program.
using Moves = std::vector<std::pair<std::string, std::string>>;   // (new file, the file it replaced; "" if there was none): Windows swaps file by file
struct Probation {
  std::string version, sha; int starts = 0; Moves moves;
  bool empty() const { return sha.empty(); }
};
inline Probation probation_load(const std::string& file) {
  Probation p; std::ifstream f(file); std::string ln; if (!std::getline(f, ln)) return p;
  std::istringstream is(ln); if (!(is >> p.version >> p.sha >> p.starts)) return Probation();
  while (std::getline(f, ln)) if (ln.rfind("move ", 0) == 0) { const size_t t = ln.find('\t', 5); if (t != std::string::npos) p.moves.push_back({ln.substr(5, t - 5), ln.substr(t + 1)}); }
  return p;
}
inline void probation_save(const std::string& file, const Probation& p) {
  { std::ofstream f(file + ".tmp"); f << p.version << ' ' << p.sha << ' ' << p.starts << "\n"; for (auto& m : p.moves) f << "move " << m.first << '\t' << m.second << "\n"; }
  std::error_code ec; os::rename(file + ".tmp", file, ec);
}
inline bool bad_has(const std::string& file, const std::string& sha) { std::ifstream f(file); std::string h; while (f >> h) if (h == sha) return true; return false; }
inline void bad_add(const std::string& file, const std::string& sha) { if (!bad_has(file, sha)) std::ofstream(file, std::ios::app) << sha << "\n"; }

inline std::vector<std::string>& saved_args() { static std::vector<std::string> a; return a; }   // argv of this process, to start the same command again
inline void remember_args(int argc, char** argv) { saved_args().assign(argv, argv + argc); }
#ifdef _WIN32
// ---- Windows: a running program cannot be overwritten or deleted, but it CAN be renamed ---------------------------------------------------------------------------------------------------------------
// The release is a zip with one folder (synczero.exe, START-HERE.txt, README.md, docs/, ...). The installed program is synczero.exe, the launcher with the three builds inside: it passes its own path
// in SYNCZERO_LAUNCHER to the build it runs (that build is a different file, in %LOCALAPPDATA%\synczero\bin, which nothing replaces). An install renames each file that exists to NAME.old and moves the new
// one in (the running synczero.exe included: that is allowed); `restart` ends the node with kRestartExit, and the launcher - which still runs from the renamed file - starts the NEW synczero.exe with the
// same arguments and waits for it. Old `.old` files are removed at the next start, the ones that are still running a bit later.
inline std::string install_root() {
  const char* l = getenv("SYNCZERO_LAUNCHER"); if (!l || !*l) return ""; std::error_code ec; const fs::path exe(l), dir = exe.parent_path();
  if (!fs::exists(exe, ec) || !fs::exists(dir / "START-HERE.txt", ec)) return "";   // not started through synczero.exe of a release folder
  return dir.string();
}
inline std::string tar_program() {   // tar.exe (bsdtar) is part of Windows 10 and later; the one in System32, not whatever else is on the PATH
  char b[MAX_PATH]; const UINT n = GetSystemDirectoryA(b, sizeof b); if (n > 0 && n < sizeof b) { const std::string p = std::string(b) + "\\tar.exe"; std::error_code ec; if (fs::exists(p, ec)) return p; }
  return "tar";
}
inline bool run(const std::vector<std::string>& argv, std::string* out = nullptr) {   // no shell; true if it exited with 0; out: what it printed
  std::string cmd; for (auto& a : argv) { if (!cmd.empty()) cmd += ' '; cmd += '"' + a + '"'; }
  SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE}; HANDLE rd = nullptr, wr = nullptr, nul = CreateFileA("NUL", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
  STARTUPINFOA si{}; si.cb = sizeof si; si.dwFlags = STARTF_USESTDHANDLES; si.hStdInput = nul;
  if (out) { if (!CreatePipe(&rd, &wr, &sa, 0)) { CloseHandle(nul); return false; } SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0); si.hStdOutput = si.hStdError = wr; } else si.hStdOutput = si.hStdError = nul;
  PROCESS_INFORMATION pi{}; const BOOL ok = CreateProcessA(nullptr, cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
  CloseHandle(nul); if (wr) CloseHandle(wr);
  if (!ok) { const DWORD e = GetLastError(); if (rd) CloseHandle(rd); if (out) *out = "[cannot start " + argv[0] + ": error " + std::to_string(e) + "]"; return false; }
  if (out) { out->clear(); char b[4096]; DWORD n; while (ReadFile(rd, b, sizeof b, &n, nullptr) && n > 0) out->append(b, n); CloseHandle(rd); }
  WaitForSingleObject(pi.hProcess, INFINITE); DWORD code = 1; GetExitCodeProcess(pi.hProcess, &code); CloseHandle(pi.hProcess); CloseHandle(pi.hThread);
  if (out && code != 0) *out += "[exit code " + std::to_string(code) + "]"; return code == 0;
}
inline bool install(const std::string& package_file, const Manifest& m, const std::string& root, std::string& err, Moves* moved = nullptr, const std::string& needs = "") {   // needs: the formats of the data on this machine ("state=1 node=1"): a release that cannot read them is refused
  std::error_code ec; const std::string tmp = root + ".new";
  HANDLE lk = INVALID_HANDLE_VALUE; for (int i = 0; i < 600 && lk == INVALID_HANDLE_VALUE; i++) { lk = CreateFileA((root + ".update.lock").c_str(), GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr); if (lk == INVALID_HANDLE_VALUE) Sleep(100); }   // (another node of this machine may be installing: wait up to a minute)
  if (lk == INVALID_HANDLE_VALUE) { err = "cannot write next to " + root; return false; }
  struct Unlock { HANDLE h; ~Unlock() { CloseHandle(h); } } unlock{lk};
  { std::ifstream f(root + "/.installed"); std::string h; if (f >> h && h == m.sha512) return true; }   // already done by another node
  fs::remove_all(tmp, ec); fs::create_directories(tmp, ec); if (ec) { err = "cannot create " + tmp + ": " + ec.message(); return false; }
  struct Clean { const std::string& d; ~Clean() { std::error_code e; fs::remove_all(d, e); } } clean{tmp};
  if (!run({tar_program(), "-xf", package_file, "-C", tmp})) { err = "cannot unpack the package (tar.exe is part of Windows 10 and later)"; return false; }
  std::string top; int dirs = 0; for (auto& e : fs::directory_iterator(tmp, ec)) { if (e.is_directory()) { top = e.path().string(); dirs++; } else dirs += 100; }
  if (dirs != 1) { err = "the package does not hold exactly one folder"; return false; }
  if (!fs::exists(top + "/synczero.exe") || !fs::exists(top + "/START-HERE.txt")) { err = "the package is not a synczero release (synczero.exe / START-HERE.txt missing)"; return false; }
  std::string said;   // the new program must start, say the version of the release and compute the arithmetic class the manifest names
  if (!run({top + "/synczero.exe", "version"}, &said) || said.find(m.version) == std::string::npos || said.find("arithmetic: " + m.numerics + " (") == std::string::npos) {
    err = "the new program does not start, or does not say what the manifest says (" + m.version + ", " + m.numerics + "): " + said.substr(0, 160); return false; }
  { std::string why; if (!needs.empty() && !formats::program_reads(said, needs, why)) { err = why; return false; } }
  std::vector<fs::path> files; for (auto& e : fs::recursive_directory_iterator(top, ec)) if (e.is_regular_file()) { const fs::path rel = fs::relative(e.path(), top); if (*rel.begin() != "models" && rel != ".installed") files.push_back(rel); }   // (models/ is the user's: it is not replaced)
  std::stable_sort(files.begin(), files.end(), [](const fs::path& a, const fs::path& b) { return (a == "synczero.exe") > (b == "synczero.exe"); });   // (the program first: if that fails, nothing has changed)
  struct Moved { fs::path dest, old; }; std::vector<Moved> done;
  auto rollback = [&] { for (auto it = done.rbegin(); it != done.rend(); ++it) { std::error_code e; fs::remove(it->dest, e); if (!it->old.empty()) os::rename(it->old, it->dest, e); } };
  for (auto& rel : files) {
    const fs::path dest = fs::path(root) / rel, src = fs::path(top) / rel; fs::create_directories(dest.parent_path(), ec); fs::path old;
    if (fs::exists(dest, ec)) {
      old = dest; old += ".old"; fs::remove(old, ec); if (fs::exists(old, ec)) { old = dest; old += ".old" + std::to_string(GetTickCount()); }   // (an older .old may still be running: the launcher of the version before)
      os::rename(dest, old, ec); if (ec) { err = "cannot move " + dest.string() + " aside: " + ec.message(); rollback(); return false; }
    }
    os::rename(src, dest, ec); if (ec) { const std::string why = ec.message(); std::error_code e; if (!old.empty()) os::rename(old, dest, e); err = "cannot put " + dest.string() + " in place: " + why; rollback(); return false; }
    done.push_back({dest, old});
  }
  { std::ofstream f(root + "/.installed"); f << m.sha512 << "\n"; }
  if (moved) for (auto& d : done) moved->push_back({d.dest.string(), d.old.string()});
  return true;
}
// Puts the files of the previous program back (the new ones get the name NAME.bad). false only if that was not possible; true also if the installed release is not `sha` any more (already done).
inline bool rollback(const std::string& root, const std::string& sha, const Moves& moves, std::string& err) {
  HANDLE lk = INVALID_HANDLE_VALUE; for (int i = 0; i < 600 && lk == INVALID_HANDLE_VALUE; i++) { lk = CreateFileA((root + ".update.lock").c_str(), GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr); if (lk == INVALID_HANDLE_VALUE) Sleep(100); }
  if (lk == INVALID_HANDLE_VALUE) { err = "cannot lock " + root; return false; }
  struct Unlock { HANDLE h; ~Unlock() { CloseHandle(h); } } unlock{lk};
  { std::ifstream f(root + "/.installed"); std::string h; if (!(f >> h) || h != sha) return true; }
  if (moves.empty()) { err = "the update did not record which files it replaced"; return false; }
  std::error_code ec; bool any = false;
  for (auto it = moves.rbegin(); it != moves.rend(); ++it) {
    const fs::path dest(it->first), old(it->second), bad = fs::path(it->first + ".bad");
    fs::remove(bad, ec); os::rename(dest, bad, ec); if (ec && fs::exists(dest)) { err = "cannot move " + dest.string() + " aside: " + ec.message(); return false; }
    if (!old.empty()) { os::rename(old, dest, ec); if (ec) { err = "cannot put " + dest.string() + " back: " + ec.message(); return false; } any = true; }
  }
  fs::remove(root + "/.installed", ec); (void)any; return true;
}
inline void cleanup_old(const std::string& root) {   // the files an earlier update moved aside, as far as nothing runs from them any more
  std::error_code ec; for (auto& e : fs::recursive_directory_iterator(root, ec)) if (e.is_regular_file() && e.path().extension().string().rfind(".old", 0) == 0) { std::error_code r; fs::remove(e.path(), r); }
  // every release unpacks its own build into %LOCALAPPDATA%\synczero\bin and nothing replaces it: of those, the newest three stay (the running one is among them; a build still running cannot be deleted anyway)
  const char* l = getenv("SYNCZERO_LAUNCHER"); if (l && *l) { const std::string me = os::exe_path(); if (!me.empty()) logrotate::prune_old(fs::path(me).parent_path().string(), "synczero-", ".exe", 3, me); }
}
[[noreturn]] inline void restart(const std::string&) { fflush(stdout); fflush(stderr); _exit(kRestartExit); }
#else
inline void cleanup_old(const std::string&) {}
// ---- the installed program ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
// A release install is a folder with `synczero` (the launcher), `libexec/` and START-HERE.txt; the running build is libexec/synczero-<cpu>, or - one build only - synczero itself.
// Computed once at the start: after an update has swapped the folders, /proc/self/exe of a node that has not restarted yet points into the OLD folder.
inline std::string install_root() {
  std::error_code ec; const fs::path exe = fs::read_symlink("/proc/self/exe", ec); if (ec) return "";
  fs::path dir = exe.parent_path(); if (dir.filename() == "libexec") dir = dir.parent_path();
  if (!fs::exists(dir / "START-HERE.txt", ec) || !fs::exists(dir / "synczero", ec)) return "";   // a build in a source tree, a copy of the binary: not a release install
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
inline bool install(const std::string& package_file, const Manifest& m, const std::string& root, std::string& err, Moves* = nullptr, const std::string& needs = "") {
  std::error_code ec; const std::string tmp = root + ".new", old = root + ".old";
  const int lk = ::open((root + ".update.lock").c_str(), O_CREAT | O_RDWR, 0644); if (lk < 0) { err = "cannot write next to " + root; return false; }
  struct Unlock { int fd; ~Unlock() { flock(fd, LOCK_UN); ::close(fd); } } unlock{lk};
  for (int i = 0; i < 600 && flock(lk, LOCK_EX | LOCK_NB) != 0; i++) usleep(100000);   // (another node of this machine may be installing: wait up to a minute)
  { std::ifstream f(root + "/.installed"); std::string h; if (f >> h && h == m.sha512) return true; }   // already done
  fs::remove_all(tmp, ec); fs::create_directories(tmp, ec); if (ec) { err = "cannot create " + tmp + ": " + ec.message(); return false; }
  if (!run({"tar", "-xzf", package_file, "-C", tmp, "--no-same-owner"})) { err = "cannot unpack the package (is `tar` installed?)"; fs::remove_all(tmp, ec); return false; }
  std::string top; int dirs = 0; for (auto& e : fs::directory_iterator(tmp, ec)) { if (e.is_directory()) { top = e.path().string(); dirs++; } else dirs += 100; }
  if (dirs != 1) { err = "the package does not hold exactly one folder"; fs::remove_all(tmp, ec); return false; }
  if (!fs::exists(top + "/synczero") || !fs::exists(top + "/START-HERE.txt")) { err = "the package is not a synczero release (synczero / START-HERE.txt missing)"; fs::remove_all(tmp, ec); return false; }
  std::string said;   // the new program must start, say the version of the release and compute the arithmetic class the manifest names
  if (!run({top + "/synczero", "version"}, &said) || said.find(m.version) == std::string::npos || said.find("arithmetic: " + m.numerics + " (") == std::string::npos) {
    err = "the new program does not start, or does not say what the manifest says (" + m.version + ", " + m.numerics + "): " + said.substr(0, 160); fs::remove_all(tmp, ec); return false; }
  { std::string why; if (!needs.empty() && !formats::program_reads(said, needs, why)) { err = why; fs::remove_all(tmp, ec); return false; } }   // (a release that would be a downgrade over data that a newer release has changed)
  { std::ofstream f(top + "/.installed"); f << m.sha512 << "\n"; }
  fs::remove_all(old, ec);
  os::rename(root, old, ec); if (ec) { err = "cannot move " + root + " aside: " + ec.message(); fs::remove_all(tmp, ec); return false; }
  os::rename(top, root, ec); if (ec) { const std::string why = ec.message(); os::rename(old, root, ec); err = "cannot put the new program in place: " + why; fs::remove_all(tmp, ec); return false; }
  fs::remove_all(tmp, ec); return true;
}

// Puts the previous folder back (the new one becomes ROOT.bad). true also if the installed release is not `sha` any more (another node of this machine has rolled back already).
inline bool rollback(const std::string& root, const std::string& sha, const Moves&, std::string& err) {
  std::error_code ec; const std::string old = root + ".old", bad = root + ".bad";
  const int lk = ::open((root + ".update.lock").c_str(), O_CREAT | O_RDWR, 0644); if (lk < 0) { err = "cannot write next to " + root; return false; }
  struct Unlock { int fd; ~Unlock() { flock(fd, LOCK_UN); ::close(fd); } } unlock{lk};
  for (int i = 0; i < 600 && flock(lk, LOCK_EX | LOCK_NB) != 0; i++) usleep(100000);
  { std::ifstream f(root + "/.installed"); std::string h; if (!(f >> h) || h != sha) return true; }
  if (!fs::exists(old, ec)) { err = "there is no previous program (" + old + ")"; return false; }
  fs::remove_all(bad, ec); os::rename(root, bad, ec); if (ec) { err = "cannot move " + root + " aside: " + ec.message(); return false; }
  os::rename(old, root, ec); if (ec) { const std::string why = ec.message(); os::rename(bad, root, ec); err = "cannot put the previous program back: " + why; return false; }
  return true;
}

// Starts this command again from the program in `root`. Descriptors are closed first (the node's directory lock and sockets must not be inherited); the caller has stopped the children.
[[noreturn]] inline void restart(const std::string& root) {
  for (int f = 3; f < 4096; f++) close(f);
  std::vector<char*> a; const std::string launcher = root + "/synczero"; std::vector<std::string> args = saved_args(); if (args.empty()) args.push_back("synczero"); args[0] = launcher;
  for (auto& s : args) a.push_back(const_cast<char*>(s.c_str())); a.push_back(nullptr);
  sigset_t none; sigemptyset(&none); pthread_sigmask(SIG_SETMASK, &none, nullptr);   // (the new process must not inherit blocked stop signals)
  setenv("SYNCZERO_AFTER_UPDATE", "1", 1);   // (the new program looks for the swarm's leader for longer before it would lead the swarm itself: the others may be electing one right now)
  execv(launcher.c_str(), a.data()); _exit(127);
}

#endif

}  // namespace swarm::update
