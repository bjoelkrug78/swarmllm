// Format versions (src/formats.hpp): a directory from before the versions is format 1; a newer format is refused; a migration keeps a copy, changes the files and the FORMAT file, can be undone by release; a failed
// migration puts everything back; what `synczero version` says is read back; and a release that cannot read what is on disk is found out.
#include <cstdio>
#include <fstream>
#ifdef _WIN32
#include <stdlib.h>
#define setenv(k, v, o) _putenv_s(k, v)
#define unsetenv(k) _putenv_s(k, "")
#endif
#include "formats.hpp"
using namespace swarm;
namespace fs = std::filesystem;
static int fails = 0, checks = 0;
#define CHECK(c, msg) do { checks++; if (!(c)) { fails++; printf("FAIL: %s\n", msg); } } while (0)
static std::string slurp(const std::string& p) { std::ifstream f(p); return std::string((std::istreambuf_iterator<char>(f)), {}); }
int main() {
  const std::string d = "/tmp/synczero_test_formats"; fs::remove_all(d); fs::create_directories(d); std::string err;
  // 1) a directory from before: format 1, and the file is written
  CHECK(formats::read_node_format(d) == 0, "no FORMAT file yet"); CHECK(formats::prepare_node_dir(d, "0.3.0", err), "an old directory is fine"); CHECK(formats::read_node_format(d) == 1, "and gets format 1");
  // 2) a newer directory is refused, and left alone
  formats::write_node_format(d, 7); CHECK(!formats::prepare_node_dir(d, "0.3.0", err), "a newer format is refused"); CHECK(err.find("format 7") != std::string::npos && err.find("newer synczero") != std::string::npos, "and the message says why"); CHECK(formats::read_node_format(d) == 7, "the directory is not touched");
  // 3) a migration from 1 to 2 (the program reads format 2)
  formats::write_node_format(d, 1); { std::ofstream f(d + "/test-data.txt"); f << "before\n"; }
  setenv("SYNCZERO_TEST_NODE_FORMAT", "2", 1); setenv("SYNCZERO_TEST_MIGRATE", "1", 1);
  CHECK(formats::prepare_node_dir(d, "0.4.0", err), "the migration runs"); CHECK(formats::read_node_format(d) == 2, "the directory is format 2"); CHECK(slurp(d + "/test-data.txt") == "before\nmigrated to format 2\n", "the file was changed"); CHECK(fs::exists(d + "/test-new.txt"), "a new file was made");
  CHECK(slurp(d + "/migrations/1-to-2/files/test-data.txt") == "before\n", "a copy of the original was kept"); CHECK(formats::prepare_node_dir(d, "0.4.0", err) && slurp(d + "/test-data.txt") == "before\nmigrated to format 2\n", "a second start does nothing more");
  // 4) the release is rolled back: the copy is put back, the new file is gone, format 1 again; and an OTHER release's migrations are not undone
  CHECK(formats::undo_migrations(d, "0.9.9") == 0, "another release's migrations are not undone"); CHECK(formats::read_node_format(d) == 2, "still format 2");
  CHECK(formats::undo_migrations(d, "0.4.0") == 1, "the migration of the rolled-back release is undone"); CHECK(formats::read_node_format(d) == 1, "format 1 again"); CHECK(slurp(d + "/test-data.txt") == "before\n", "the file is what it was"); CHECK(!fs::exists(d + "/test-new.txt"), "the new file is gone");
  unsetenv("SYNCZERO_TEST_NODE_FORMAT"); CHECK(formats::prepare_node_dir(d, "0.3.0", err), "the older program reads the directory again");
  // 5) a migration that fails puts everything back; and a missing step is said
  fs::remove_all(d); fs::create_directories(d); formats::write_node_format(d, 1); setenv("SYNCZERO_TEST_NODE_FORMAT", "3", 1); CHECK(!formats::prepare_node_dir(d, "0.5.0", err) && err.find("no migration from format 2 to 3") != std::string::npos, "a missing step is said (after the first one worked)");
  CHECK(formats::read_node_format(d) == 2, "the first step stays done");
  unsetenv("SYNCZERO_TEST_NODE_FORMAT"); unsetenv("SYNCZERO_TEST_MIGRATE");
  // 6) what the version command says, and an update's check
  const std::string said = "synczero 0.4.0\narithmetic: portable-1 (x)\n" + formats::describe() + "\n"; CHECK(said.find("formats: state 1 node 1 proto 1") != std::string::npos, "the version line");
  CHECK(formats::program_reads(said, "state=1 node=1", err), "a release that reads what is there"); CHECK(!formats::program_reads(said, "node=2", err) && err.find("format 2") != std::string::npos, "a release that is too old for the data is found out"); CHECK(!formats::program_reads(said, "state=3 node=1", err), "also for the state of the swarm");
  CHECK(formats::program_reads("synczero 0.2.0\narithmetic: portable-1\n", "state=1 node=1", err), "a release from before the versions counts as format 1"); CHECK(formats::state_format_of("format 4\nconfig 1 2\n") == 4 && formats::state_format_of("config 1 2\n") == 1, "the state's first line");
  fs::remove_all(d); printf("formats: %d checks, %d failed\n", checks, fails); if (fails == 0) puts("all format tests passed"); return fails ? 1 : 0;
}
