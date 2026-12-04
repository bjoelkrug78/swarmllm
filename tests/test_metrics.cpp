// /metrics (src/metrics.hpp): a status made by hand comes out as valid Prometheus text with the numbers in it, labels are escaped, and a missing field is 0 instead of a crash.
#include <cstdio>
#include <regex>
#include <sstream>
#include "metrics.hpp"
using namespace swarm;
static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); fails++; } } while (0)
int main() {
  Json s = Json::parse(R"({"health":"yellow","network":{"nodes_alive":3,"nodes_total":4,"disk_used_bytes":1234567890},"totals":{"trained_tokens":1.5e9,"requests":42},"serving":{"version":7,"precision":"int8"},
    "audit":{"runs":5,"mismatches":1,"distrusted":["a","b"]},"training":{"active":true,"step":900,"loss":2.5},"nodes":[{"label":"he said \"hi\"","state":"alive","availability":0.99},{"name":"n2","state":"dead","availability":0.5}]})");
  const std::string o = metrics::prometheus(s); std::istringstream is(o); std::string l; const std::regex ok(R"(^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})? (-?[0-9.eE+-]+)$)"); int samples = 0;
  while (std::getline(is, l)) { if (l.empty() || l.rfind("# HELP ", 0) == 0 || l.rfind("# TYPE ", 0) == 0) continue; CHECK(std::regex_match(l, ok), "not a sample: %s", l.c_str()); samples++; }
  CHECK(o.find("synczero_health 1\n") != std::string::npos, "yellow is 1");
  CHECK(o.find("synczero_nodes_alive 3\n") != std::string::npos && o.find("synczero_disk_used_bytes 1234567890\n") != std::string::npos, "network numbers");
  CHECK(o.find("synczero_trained_tokens_total 1500000000\n") != std::string::npos, "counter: %s", o.substr(o.find("synczero_trained_tokens_total"), 50).c_str());
  CHECK(o.find("synczero_serving_int8 1\n") != std::string::npos && o.find("synczero_serving_version 7\n") != std::string::npos, "serving");
  CHECK(o.find("synczero_audit_distrusted_nodes 2\n") != std::string::npos && o.find("synczero_training_active 1\n") != std::string::npos, "audit and training");
  CHECK(o.find("synczero_node_up{node=\"he said \\\"hi\\\"\"} 1\n") != std::string::npos && o.find("synczero_node_up{node=\"n2\"} 0\n") != std::string::npos, "node labels are escaped");
  CHECK(o.find("synczero_model_parameters 0\n") != std::string::npos, "a missing field is 0");
  printf(fails ? "FAILED\n" : "metrics: %d samples, all valid\n", samples); return fails ? 1 : 0;
}
