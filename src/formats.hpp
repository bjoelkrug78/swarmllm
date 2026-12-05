// Format versions, and what a program does when it meets data that is not its own (docs/DESIGN.md, "Format versions and upgrades"). Nodes update themselves, so programs of DIFFERENT releases meet - during a rolling
// update, after a rollback, when a node that lagged behind is elected leader - and every file and every message must say which format it is in:
//   * the leader's state (master.txt): a first line "format N"; a program that finds a NEWER format does not lead it (and must not rewrite it: what it does not understand would be lost); unknown LINES of the same
//     format are kept and written back
//   * a node's data directory: the file FORMAT ("synczero-node-format N"); a program that finds a newer one stops with a message instead of working on files it does not understand
//   * the heartbeat: "proto N" at the end; a leader refuses a node whose protocol is older than the oldest it still speaks (kMinProto)
//   * an update: before the folders are swapped, the NEW program is asked which formats it reads (`synczero version` prints a line "formats: state S node N proto P"); a release that cannot read what is on disk is
//     refused (a downgrade over data that a newer release has changed)
// An OLDER format is migrated by the newer program at its start: first a copy of every file the migration touches is kept (migrations/N-from-to-to/), then the files are changed, then the FORMAT file; if the
// release is rolled back (src/update.hpp), the copy is put back first, so that the older program can read its data again. The state is format 2 only for a swarm of arch 1 (an older program refuses it; a swarm of the original architecture stays format 1 and no file is migrated). No migration of a directory exists yet (node format 1); the machinery is tested with a made-up one.
#pragma once
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

namespace swarm::formats {
namespace fs = std::filesystem;

inline int env_int(const char* name, int dflt) { const char* e = getenv(name); return e && *e ? atoi(e) : dflt; }
inline int kState() { return env_int("SYNCZERO_TEST_STATE_FORMAT", 3); }    // master.txt (the replicated state of the swarm): the newest format this program reads. Format 2: the config carries an architecture (arch 1, Llama-style blocks)
// The format a state is WRITTEN in: the oldest one that can say everything in it, so that a swarm of the original architecture can still be read by older programs (tests: the env switch says it).
inline int state_write_format(int arch, bool moe = false) { return getenv("SYNCZERO_TEST_STATE_FORMAT") ? kState() : (moe ? 3 : arch ? 2 : 1); }   // format 3: a swarm with a mixture of experts (an older program would read its config as a dense model)
inline int kNode() { return env_int("SYNCZERO_TEST_NODE_FORMAT", 1); }      // a node's data directory
inline int kProto() { return env_int("SYNCZERO_TEST_PROTO", 3); }           // the heartbeat and the commands between nodes. 2 (v0.7): understands a mixture of experts (a config with x<E>t<k>); a leader grows a swarm into experts only when every live node speaks 2. 3 (v0.8): RUNY (fan-out serving of a block's expert groups) and OUTERSTAGE (the outer step of islands at the shard holders); a leader fans out only when every live node speaks 3
inline int kMinProto() { return env_int("SYNCZERO_TEST_MIN_PROTO", 1); }    // the oldest protocol this program still talks to

// What `synczero version` says (and what an update asks the new program): the newest format of each kind that this program reads and writes.
inline std::string describe() { return "formats: state " + std::to_string(kState()) + " node " + std::to_string(kNode()) + " proto " + std::to_string(kProto()) + " (oldest peer protocol " + std::to_string(kMinProto()) + ")"; }
// Does the program whose `version` output is `said` read what `needs` ("state=1 node=2") says is on disk? err: why not.
inline bool program_reads(const std::string& said, const std::string& needs, std::string& err) {
  const size_t p = said.find("formats: "); if (p == std::string::npos) return true;   // (a release from before formats were versioned: its formats are 1, which every directory has had so far)
  int st = 1, nd = 1; { std::istringstream is(said.substr(p + 9)); std::string k; while (is >> k) { int v = 0; if (k == "state") { is >> v; st = v; } else if (k == "node") { is >> v; nd = v; } else if (k == "(oldest") break; } }
  std::istringstream is(needs); std::string kv;
  while (is >> kv) { const size_t e = kv.find('='); if (e == std::string::npos) continue; const std::string k = kv.substr(0, e); const int v = atoi(kv.c_str() + e + 1);
    if (k == "state" && v > st) { err = "the new program reads the state of the swarm in format " + std::to_string(st) + " at most, and the data here is in format " + std::to_string(v) + " (a newer release has changed it: a downgrade would lose it)"; return false; }
    if (k == "node" && v > nd) { err = "the new program reads a node's data directory in format " + std::to_string(nd) + " at most, and this one is in format " + std::to_string(v) + " (a newer release has changed it: a downgrade would lose it)"; return false; } }
  return true;
}

// ---- the files ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
inline int read_node_format(const std::string& dir) { std::ifstream f(dir + "/FORMAT"); std::string tag; int n = 0; if (f >> tag >> n && tag == "synczero-node-format") return n; return 0; }   // 0: no such file (a directory from before)
inline void write_node_format(const std::string& dir, int n) { std::error_code ec; fs::create_directories(dir, ec); const std::string tmp = dir + "/FORMAT.tmp"; { std::ofstream f(tmp); f << "synczero-node-format " << n << "\n"; } fs::rename(tmp, dir + "/FORMAT", ec); }
// The format of a state text ("format N" as its first line; none: 1).
inline int state_format_of(const std::string& text) { std::istringstream is(text); std::string k; int n = 0; if (is >> k >> n && k == "format") return n; return 1; }

// ---- migrations --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
struct Migration {
  int from = 0, to = 0; std::string what;
  std::function<std::vector<std::string>(const std::string& dir)> files;   // the files (relative to the directory) the migration will change: they are copied first
  std::function<bool(const std::string& dir, std::string& err)> run;
};
inline std::vector<Migration> node_migrations() {
  std::vector<Migration> v;
  if (getenv("SYNCZERO_TEST_MIGRATE")) {   // tests only: a made-up migration of the node directory from format 1 to 2 (it adds a line to a file and writes a new one)
    v.push_back({1, 2, "test migration", [](const std::string&) { return std::vector<std::string>{"test-data.txt", "test-new.txt"}; },
                 [](const std::string& dir, std::string& err) { std::ofstream f(dir + "/test-data.txt", std::ios::app); if (!f) { err = "cannot write test-data.txt"; return false; } f << "migrated to format 2\n"; std::ofstream g(dir + "/test-new.txt"); g << "new in format 2\n"; return true; }});
  }
  return v;
}
inline void copy_file(const std::string& from, const std::string& to) { std::error_code ec; fs::create_directories(fs::path(to).parent_path(), ec); fs::copy_file(from, to, fs::copy_options::overwrite_existing, ec); }
// Makes the directory ready for THIS program. Returns false (err says why) when it cannot be used: a newer format, or a migration that failed (and was undone). `version` is this program's release.
inline bool prepare_node_dir(const std::string& dir, const std::string& version, std::string& err) {
  std::error_code ec; fs::create_directories(dir, ec); int have = read_node_format(dir); const int want = kNode();
  if (have == 0) { have = 1; write_node_format(dir, 1); }                 // a directory from before formats were versioned is format 1
  if (have > want) { err = "this data directory is in format " + std::to_string(have) + ", written by a newer synczero; this program (release " + version + ") reads format " + std::to_string(want) + " at most. Run the newer release, or restore a backup of the directory from before it was changed"; return false; }
  const auto migs = node_migrations();
  while (have < want) {
    const Migration* m = nullptr; for (auto& x : migs) if (x.from == have) m = &x;
    if (!m) { err = "no migration from format " + std::to_string(have) + " to " + std::to_string(want) + " of the data directory"; return false; }
    const std::string bk = dir + "/migrations/" + std::to_string(m->from) + "-to-" + std::to_string(m->to);
    fs::remove_all(bk, ec); fs::create_directories(bk, ec); std::vector<std::string> files = m->files(dir); files.push_back("FORMAT");
    std::ofstream idx(bk + "/index"); for (auto& f : files) { const bool had = fs::exists(dir + "/" + f, ec); idx << (had ? "had " : "new ") << f << "\n"; if (had) copy_file(dir + "/" + f, bk + "/files/" + f); } idx.close();
    std::string why; if (!m->run(dir, why)) {   // (undone at once)
      std::ifstream in(bk + "/index"); std::string tag, f; while (in >> tag >> f) { if (tag == "had") copy_file(bk + "/files/" + f, dir + "/" + f); else fs::remove(dir + "/" + f, ec); }
      err = "the migration of the data directory from format " + std::to_string(m->from) + " to " + std::to_string(m->to) + " failed (" + why + "); the files were put back"; return false; }
    write_node_format(dir, m->to); { std::ofstream mk(dir + "/migrated", std::ios::app); mk << m->to << " " << m->from << " " << version << " " << bk << "\n"; }
    have = m->to;
  }
  return true;
}
// A release is being rolled back: the migrations that IT made are undone (the copies put back), the newest first, so that the older program can read the directory. Returns how many were undone.
inline int undo_migrations(const std::string& dir, const std::string& version) {
  std::ifstream in(dir + "/migrated"); if (!in) return 0; std::vector<std::vector<std::string>> rows; std::string line;
  while (std::getline(in, line)) { std::istringstream is(line); std::vector<std::string> r; std::string w; while (is >> w) r.push_back(w); if (r.size() >= 4) rows.push_back(r); }
  in.close(); int undone = 0; std::error_code ec;
  while (!rows.empty() && rows.back()[2] == version) {
    const std::string bk = rows.back()[3]; std::ifstream idx(bk + "/index"); std::string tag, f; while (idx >> tag >> f) { if (tag == "had") copy_file(bk + "/files/" + f, dir + "/" + f); else fs::remove(dir + "/" + f, ec); }
    rows.pop_back(); undone++; }
  { std::ofstream out(dir + "/migrated", std::ios::trunc); for (auto& r : rows) out << r[0] << " " << r[1] << " " << r[2] << " " << r[3] << "\n"; }
  return undone;
}

}  // namespace swarm::formats
