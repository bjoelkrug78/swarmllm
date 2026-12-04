// What the HTTP API server needs from "something that can generate text".
// LocalBackend: whole model in this process. DistBackend (master.hpp): pipeline over workers.
#pragma once
#include "bpe.hpp"
#include <functional>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "json.hpp"

namespace swarm {

// Thrown when the model is temporarily out of service (e.g. during a weight update): HTTP 503.
struct ServiceUnavailable : std::runtime_error { using std::runtime_error::runtime_error; };

// Which version of the model answered the request this thread handled last (a model that is being trained is served at published versions) and how often the
// request was moved to a newer one while it ran. Set by a backend that has versions; version < 0: not applicable.
struct Served { long version = -1; int moved = 0; };
inline thread_local Served g_served;

// The headers of an HTTP request (names lower-cased), plus ":peer" - the address the connection came from - and ":local" - the address it connected to.
using Headers = std::map<std::string, std::string>;

// What the entry point decided about a request: it may run (and is accounted for at the end), or it is refused with an HTTP code, a message and a Retry-After.
struct Admission { bool ok = true; int code = 200; std::string message; long retry_after = 0; std::string headers; int who = 0; std::string key; double cost = 0; };

struct Backend {
  virtual ~Backend() = default;
  virtual Admission admit(const Headers& /*h*/, int /*prompt_tokens*/, int /*max_tokens*/) { return {}; }   // may this request run? (budgets, rate limits)
  virtual void settle(const Admission& /*a*/, int /*prompt_tokens*/, int /*new_tokens*/) {}              // it ended: charge what it really used
  // Append up to max_new sampled bytes after `toks`; emit(byte) returns false to stop. May throw.
  virtual void generate(std::vector<int> toks, int max_new, float temp, int top_k, std::mt19937_64& rng, const std::function<bool(int)>& emit) = 0;
  virtual Json status() = 0;
  virtual Json status_full() { return status(); }   // every node listed (a big swarm's /status lists a few hundred)
  virtual std::string describe() = 0;
  virtual std::string ui() { return ""; }   // optional HTML page served at /ui
  virtual std::string metrics() { return ""; }   // optional Prometheus text served at /metrics
  // The swarm's tokenizer, if the model has one (src/bpe.hpp): the server turns text into token ids and token ids back into bytes with it. nullptr: a byte-level model (an id is a byte).
  virtual const bpe::Tokenizer* tokenizer() { return nullptr; }
  // Optional admin routes (e.g. POST /admin/replication). Return true if handled.
  virtual bool admin(const std::string& /*method*/, const std::string& /*path*/, const std::string& /*body*/, const Headers& /*headers*/, std::string& /*out*/, int& /*code*/) { return false; }
};

}  // namespace swarm
