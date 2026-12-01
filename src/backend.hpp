// What the HTTP API server needs from "something that can generate text".
// LocalBackend: whole model in this process. DistBackend (master.hpp): pipeline over workers.
#pragma once
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "json.hpp"

namespace swarm {

// Thrown when the model is temporarily out of service (e.g. during a weight update): HTTP 503.
struct ServiceUnavailable : std::runtime_error { using std::runtime_error::runtime_error; };

struct Backend {
  virtual ~Backend() = default;
  // Append up to max_new sampled bytes after `toks`; emit(byte) returns false to stop. May throw.
  virtual void generate(std::vector<int> toks, int max_new, float temp, int top_k, std::mt19937_64& rng, const std::function<bool(int)>& emit) = 0;
  virtual Json status() = 0;
  virtual std::string describe() = 0;
  virtual std::string ui() { return ""; }   // optional HTML page served at /ui
  // Optional admin routes (e.g. POST /admin/replication). Return true if handled.
  virtual bool admin(const std::string& /*method*/, const std::string& /*path*/, const std::string& /*body*/, std::string& /*out*/, int& /*code*/) { return false; }
};

}  // namespace swarm
