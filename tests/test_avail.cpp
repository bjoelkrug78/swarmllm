// How many copies a piece of data needs (src/avail.hpp).
#include <cmath>
#include <cstdio>
#include "avail.hpp"
using namespace swarm::avail;
static int fails = 0, checks = 0;
#define CHECK(c, msg) do { checks++; if (!(c)) { fails++; printf("FAIL: %s\n", msg); } } while (0)
int main() {
  CHECK(std::fabs(reachable({0.5, 0.5}) - 0.75) < 1e-9, "two copies of 50%: 75%");
  CHECK(std::fabs(reachable({1.0}) - 0.999) < 1e-9, "no node counts for more than 0.999");
  CHECK(reachable({}) == 0, "no copy, no chance");
  // two fresh nodes (availability 1.0) are enough for R = 2: nothing changes for a swarm of newcomers
  CHECK(copies_wanted(2, {1.0, 1.0}) == 2, "two reliable copies are enough");
  CHECK(copies_wanted(2, {0.97, 0.97}) == 2, "two nodes of 97%: 99.9%, enough");
  // two nodes that are there 60% of the time are not: a third copy, then maybe a fourth
  CHECK(copies_wanted(2, {0.6, 0.6}) == 3, "two copies of 60% need a third");
  CHECK(copies_wanted(2, {0.6, 0.6, 0.6}) == 4, "three of 60% (93.6%) need a fourth");
  CHECK(copies_wanted(2, {0.6, 0.6, 0.6, 0.6}) == 5, "four of 60% (97.4%) need a fifth: R + 3 is the limit");
  CHECK(copies_wanted(2, {0.6, 0.6, 0.6, 0.6, 0.6}) == 2, "R + 3 copies: no more are asked for (the caller keeps what it has)");
  CHECK(copies_wanted(3, {1.0}) == 3, "fewer than R copies: R");
  CHECK(copies_wanted(2, {1.0, 0.1}) == 2, "one reliable copy carries a weak one");
  // dropping a surplus copy
  CHECK(!may_drop(2, {1.0, 1.0}, 0), "never below R");
  CHECK(may_drop(2, {1.0, 1.0, 0.3}, 2), "a weak third copy goes when the others are reliable");
  CHECK(!may_drop(2, {0.6, 0.6, 0.6}, 0), "not when the rest (60% + 60%) would be too weak");
  CHECK(may_drop(2, {0.6, 0.6, 0.6, 0.6, 0.6, 0.6}, 0), "more than R + 3 copies: one may go");
  CHECK(!may_drop(2, {1.0, 1.0, 1.0}, 7), "bad index");
  printf("avail: %d checks, %d failed\n", checks, fails); if (fails == 0) puts("all availability tests passed"); return fails ? 1 : 0;
}
