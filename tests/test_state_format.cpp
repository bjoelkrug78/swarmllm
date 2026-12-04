// The leader's state file (src/master.hpp, src/formats.hpp): it starts with "format N"; lines that this program does not know are kept and written back (an older leader must not lose what a newer one added);
// a state in a NEWER format is refused (the leader must not rewrite what it does not understand); a state from before the versions loads.
#include <sstream>
#include <fstream>
#include <iostream>
#include <mutex>
#include <thread>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <future>
#include <filesystem>
#include <map>
#include <set>
#include <unordered_map>
#include <deque>
#include <memory>
#include <algorithm>
#define private public
#include "../src/master.hpp"
#undef private
using namespace swarm;
static int fails = 0, checks = 0;
#define CHECK(c, msg) do { checks++; if (!(c)) { fails++; printf("FAIL: %s\n", msg); } } while (0)
static std::string slurp(const std::string& p) { std::ifstream f(p); return std::string((std::istreambuf_iterator<char>(f)), {}); }
int main() {
  const std::string d = "/tmp/synczero_test_state"; std::filesystem::remove_all(d); std::filesystem::create_directories(d);
  Config c; c.d = 64; c.layers = 2; c.heads = 4; c.ctx = 32; c.ff = 256; Master::create(d, c, 2, 1);
  std::string t = slurp(d + "/master.txt"); CHECK(t.rfind("format 1\n", 0) == 0, "a new state starts with its format");
  // a line from a newer release of the same format
  { std::ofstream f(d + "/master.txt", std::ios::app); f << "futurekey 1 2 three\nanother_future_line with words\n"; }
  { Master m(d); CHECK(m.unknown_.size() == 2, "unknown lines are noticed"); m.save(); }
  t = slurp(d + "/master.txt"); CHECK(t.find("futurekey 1 2 three\n") != std::string::npos && t.find("another_future_line with words\n") != std::string::npos, "and written back as they were"); CHECK(t.rfind("format 1\n", 0) == 0, "the format line is still first");
  { Master m(d); m.save(); } t = slurp(d + "/master.txt"); size_t n = 0, p = 0; while ((p = t.find("futurekey", p)) != std::string::npos) { n++; p++; } CHECK(n == 1, "saved again: still once, not doubled");
  // a state from before the versions
  { std::string old; std::istringstream is(t); std::string ln; while (std::getline(is, ln)) if (ln.rfind("format", 0) != 0) old += ln + "\n"; std::ofstream(d + "/master.txt", std::ios::trunc) << old; Master m(d); CHECK(m.cfg.d == 64, "a state without the line loads (format 1)"); m.save(); CHECK(slurp(d + "/master.txt").rfind("format 1\n", 0) == 0, "and gets the line"); }
  // a newer format: refused, and the file is not touched
  { std::string x = slurp(d + "/master.txt"); std::string newer = "format 99\n" + x.substr(x.find('\n') + 1); std::ofstream(d + "/master.txt", std::ios::trunc) << newer; bool threw = false; std::string why; try { Master m(d); } catch (std::exception& e) { threw = true; why = e.what(); }
    CHECK(threw && why.find("format 99") != std::string::npos && why.find("newer synczero") != std::string::npos, "a newer state is refused with a message"); CHECK(slurp(d + "/master.txt") == newer, "and left as it was"); }
  // a program that reads format 2 reads format 1 and 2 (the env switch of the tests)
  { setenv("SYNCZERO_TEST_STATE_FORMAT", "2", 1); std::string x = slurp(d + "/master.txt"); std::ofstream(d + "/master.txt", std::ios::trunc) << "format 2\n" + x.substr(x.find('\n') + 1); Master m(d); m.save(); CHECK(slurp(d + "/master.txt").rfind("format 2\n", 0) == 0, "a program of format 2 reads and writes format 2"); unsetenv("SYNCZERO_TEST_STATE_FORMAT"); }
  std::filesystem::remove_all(d); printf("state format: %d checks, %d failed\n", checks, fails); if (fails == 0) puts("all state format tests passed"); return fails ? 1 : 0;
}
