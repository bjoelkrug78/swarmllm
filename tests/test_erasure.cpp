// Erasure coding (src/erasure.hpp): any K of the K + M blocks give the data back; fewer do not.
#include <cstdio>
#include <random>
#include "erasure.hpp"
using namespace swarm::erasure;
static int fails = 0, checks = 0;
#define CHECK(c, msg) do { checks++; if (!(c)) { fails++; printf("FAIL: %s\n", msg); } } while (0)
int main() {
  std::mt19937 rng(7);
  auto rnd = [&](size_t n) { std::string s(n, '\0'); for (auto& c : s) c = (char)(rng() & 255); return s; };
  // every way to lose M of K + M blocks, for several shapes
  for (auto [k, m] : std::vector<std::pair<int, int>>{{1, 1}, {1, 3}, {2, 1}, {4, 2}, {6, 3}, {10, 4}}) {
    const std::string src = rnd(1000 + (size_t)k * 37 + 5); const auto data = split(src, k); std::vector<std::string> parity; CHECK(encode(k, m, data, parity), "encode");
    std::vector<std::string> all = data; all.insert(all.end(), parity.begin(), parity.end()); const int total = k + m; int combos = 0, good = 0;
    for (unsigned mask = 0; mask < (1u << total); mask++) {   // mask: the blocks that are LOST
      if (__builtin_popcount(mask) != m) continue; combos++;
      std::vector<std::pair<int, std::string>> have; for (int i = 0; i < total; i++) if (!(mask >> i & 1)) have.push_back({i, all[(size_t)i]});
      std::vector<std::string> out; if (decode(k, m, have, out) && join(out, src.size()) == src) good++;
    }
    CHECK(combos == good, ("every loss of M blocks is survived: K=" + std::to_string(k) + " M=" + std::to_string(m)).c_str());
    if (m > 0) { std::vector<std::pair<int, std::string>> few; for (int i = 0; i < k - 1; i++) few.push_back({i, all[(size_t)i]}); std::vector<std::string> out; CHECK(!decode(k, m, few, out), "K - 1 blocks are not enough"); }
    printf("K=%d M=%d: %d of %d loss patterns survived, overhead %.2fx (copies for the same safety: %dx)\n", k, m, good, combos, (double)(k + m) / k, m + 1);
  }
  // the data blocks are the data (systematic), duplicates and bad indexes are ignored
  { const std::string src = rnd(300); const auto data = split(src, 3); std::vector<std::string> p; encode(3, 2, data, p);
    CHECK(join(data, src.size()) == src, "split/join"); std::vector<std::pair<int, std::string>> have{{0, data[0]}, {0, data[0]}, {9, "x"}, {3, p[0]}, {4, p[1]}, {2, data[2]}}; std::vector<std::string> out;
    CHECK(decode(3, 2, have, out) && join(out, src.size()) == src, "duplicates and bad indexes are ignored"); }
  // blocks of different length are refused
  { std::vector<std::string> p; CHECK(!encode(2, 1, {"abc", "ab"}, p), "unequal blocks refused"); CHECK(!encode(200, 100, std::vector<std::string>(200, "a"), p), "K + M > 256 refused"); }
  // the field: every nonzero element has an inverse
  { bool ok = true; for (int a = 1; a < 256; a++) if (gf().mul((uint8_t)a, gf().inv((uint8_t)a)) != 1) ok = false; CHECK(ok, "inverses"); }
  printf("erasure: %d checks, %d failed\n", checks, fails); if (fails == 0) puts("all erasure tests passed"); return fails ? 1 : 0;
}
