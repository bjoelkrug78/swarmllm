// Log rotation (src/logrotate.hpp): a file that another process holds open in append mode is copied to NAME.1 and truncated in place; older copies move on, the oldest goes; a writer goes on at the start of the
// shortened file; small files are left alone; of a set of files only the newest few stay.
#include <cstdio>
#include <fstream>
#include <thread>
#include <chrono>
#include "logrotate.hpp"
using namespace swarm;
namespace fs = std::filesystem;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static std::string slurp(const std::string& p) { std::ifstream f(p, std::ios::binary); return std::string((std::istreambuf_iterator<char>(f)), {}); }
int main() {
  const std::string d = "/tmp/synczero-logrotate-test"; std::error_code ec; fs::remove_all(d, ec); fs::create_directories(d, ec); const std::string log = d + "/a.log";
  { std::ofstream f(log); f << "small\n"; }
  CHECK(!logrotate::rotate_if_big(log, 100, 2)); CHECK(slurp(log) == "small\n"); CHECK(!fs::exists(log + ".1"));
  // a writer that keeps the file open in append mode (the way the trainer and the service supervisor's child do)
  FILE* w = fopen(log.c_str(), "a"); setvbuf(w, nullptr, _IONBF, 0);
  for (int gen = 1; gen <= 4; gen++) {
    for (int i = 0; i < 20; i++) fprintf(w, "generation %d line %02d xxxxxxxxxxxxxxxxxxxxxxxx\n", gen, i);
    CHECK(logrotate::rotate_if_big(log, 100, 2));
    CHECK(fs::file_size(log) == 0);
  }
  fprintf(w, "after\n"); fclose(w);
  CHECK(slurp(log) == "after\n");   // the writer went on at the start of the file
  CHECK(slurp(log + ".1").find("generation 4 line 19") != std::string::npos);
  CHECK(slurp(log + ".2").find("generation 3 line 00") != std::string::npos);
  CHECK(!fs::exists(log + ".3"));    // keep = 2: the oldest are gone
  setenv("SYNCZERO_LOG_MAX", "10K", 1); CHECK(logrotate::max_bytes() == 10000); setenv("SYNCZERO_LOG_KEEP", "7", 1); CHECK(logrotate::keep() == 7); unsetenv("SYNCZERO_LOG_MAX"); CHECK(logrotate::max_bytes() == (64ull << 20));
  for (int i = 0; i < 5; i++) { { std::ofstream f(d + "/" + std::to_string(i) + ".tar.gz"); f << i; } fs::last_write_time(d + "/" + std::to_string(i) + ".tar.gz", fs::file_time_type::clock::now() - std::chrono::hours(10 - i)); }
  CHECK(logrotate::prune_old(d, "", ".tar.gz", 2) == 3); CHECK(fs::exists(d + "/4.tar.gz") && fs::exists(d + "/3.tar.gz") && !fs::exists(d + "/2.tar.gz"));
  fs::remove_all(d, ec); printf(fails ? "FAILED\n" : "log rotation: ok\n"); return fails ? 1 : 0;
}
