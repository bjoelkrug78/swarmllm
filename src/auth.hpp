// Who may do what (docs/DESIGN.md, "Privileges"). Three kinds of principal:
//   the OWNER   holds an Ed25519 key made when the swarm is created; its PUBLIC key is part of the swarm's replicated state, the private key never leaves the owner's
//               machine. Only the owner may change the model or the swarm: train, push, grow, change replication, maintenance. Everything the owner does is signed.
//   a NODE      holds a key of its own (see below); it may use the model within its budget (src/budget.hpp).
//   a TRAINER  is a node the owner has allowed to train (`ctl trainer allow NODE`): its own node key may sign training leases and the admin calls of a training run - and nothing else
//               (no push, no corpus, no policy, no growth of the owner's powers); the owner can take the permission back at any time.
//   anyone else (a machine that runs no node of the swarm) may not use the model at all: the swarm is used by running a node of it.
// Two credential forms for the owner, both checked with nothing but the owner's public key:
//   admin request  X-Swarm-Owner: <expiry>.<nonce>.<signature>   bound to ONE request (method, path, body hash) and good for a minute, once (nonces are remembered)
//   lease          L1.<expiry>.<signature>   a short-lived bearer the trainer / push attach to every command it sends to workers (verifying a signature costs ~2 ms,
//                  so a worker checks each lease once and remembers it). A bearer can be replayed by whoever can read the network until it expires: transport encryption
//                  (TLS) is a separate item, and members of the swarm are still trusted with each other (see the notes in the design).
#pragma once
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <ctime>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>
#include "crypto.hpp"
#include "net.hpp"

namespace swarm::auth {

inline long unix_now() { return (long)time(nullptr); }
inline std::string home_dir() { return os::home_dir(); }

// ---- key files: the 32-byte seed as 64 hex characters, mode 0600 ---------------------------------------------------------------------------------------------
inline bool save_key(const std::string& path, const crypto::KeyPair& k) {
  const std::string tmp = path + ".tmp"; const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600); if (fd < 0) return false;
  const std::string s = crypto::hex(k.seed, 32) + "\n"; const bool ok = ::write(fd, s.data(), s.size()) == (ssize_t)s.size(); ::close(fd);
  return ok && ::rename(tmp.c_str(), path.c_str()) == 0;
}
inline bool load_key(const std::string& path, crypto::KeyPair& k) {
  std::ifstream f(path); std::string h; if (!(f >> h)) return false;
  uint8_t seed[32]; if (!crypto::unhex(h, seed, 32)) return false; k = crypto::KeyPair::from_seed(seed); return true;
}
inline bool file_exists(const std::string& p) { struct stat sb{}; return ::stat(p.c_str(), &sb) == 0 && S_ISREG(sb.st_mode); }

// ---- the owner's key on THIS machine: --owner-key FILE, $SYNCZERO_OWNER_KEY, ~/.synczero/owner.key, ~/.synczero/worker/owner.key ---------------------------------
inline std::string& owner_key_override() { static std::string p; return p; }
inline std::string find_owner_key() {
  std::vector<std::string> c; if (!owner_key_override().empty()) c.push_back(owner_key_override());
  if (const char* e = getenv("SYNCZERO_OWNER_KEY")) if (*e) c.push_back(e);
  c.push_back(home_dir() + "/.synczero/owner.key"); c.push_back(home_dir() + "/.synczero/worker/owner.key");
  // (the project was called swarmllm until December 2026: an owner key kept under the old name keeps working)
  if (const char* e = getenv("SWARM" "LLM_OWNER_KEY")) if (*e) c.push_back(e);
  c.push_back(home_dir() + "/.swarm" "llm/owner.key"); c.push_back(home_dir() + "/.swarm" "llm/worker/owner.key");
  for (auto& p : c) if (file_exists(p)) return p;
  return "";
}
inline const crypto::KeyPair* owner_key() {   // null if there is none here (then privileged operations are simply not signed: a swarm that has an owner refuses them)
  static std::mutex mu; static crypto::KeyPair k; static int state = 0; std::lock_guard<std::mutex> lk(mu);
  if (state == 0) { const std::string p = find_owner_key(); state = (!p.empty() && load_key(p, k)) ? 1 : 2; }
  return state == 1 ? &k : nullptr;
}

// ---- the trainer's key on THIS machine (a node's own key, <dir>/node.key, when the owner has allowed that node to train): --trainer-key FILE or $SYNCZERO_TRAINER_KEY -------------------
inline std::string& trainer_key_override() { static std::string p; return p; }
inline const crypto::KeyPair* trainer_key() {   // null if there is none here
  static std::mutex mu; static crypto::KeyPair k; static int state = 0; std::lock_guard<std::mutex> lk(mu);
  if (state == 0) { std::string p = trainer_key_override(); if (p.empty()) if (const char* e = getenv("SYNCZERO_TRAINER_KEY")) p = e; state = (!p.empty() && file_exists(p) && load_key(p, k)) ? 1 : 2; }
  return state == 1 ? &k : nullptr;
}
// Which of the paths of the leader's admin API a TRAINER may use: the calls a training run makes, nothing that changes who may do what.
inline bool trainer_may(const std::string& path) { return path == "/admin/train" || path == "/admin/training" || path == "/admin/maintenance" || path == "/admin/grow"; }

// ---- admin requests (HTTP) -----------------------------------------------------------------------------------------------------------------------------------
inline std::string admin_message(const std::string& method, const std::string& path, const std::string& body, long expiry, const std::string& nonce) {
  return "synczero-admin-v1\n" + method + "\n" + path + "\n" + crypto::sha512_hex(body) + "\n" + std::to_string(expiry) + "\n" + nonce;
}
inline std::string admin_header_value(const crypto::KeyPair& owner, const std::string& method, const std::string& path, const std::string& body) {
  uint8_t n[16]; crypto::random_bytes(n, 16); const std::string nonce = crypto::hex(n, 16); const long expiry = unix_now() + 60;
  return std::to_string(expiry) + "." + nonce + "." + owner.sign_hex(admin_message(method, path, body, expiry, nonce));
}
// The extra header line(s) to send with an owner-only HTTP request: the owner's signature, or - on a machine that only has a trainer key - the trainer's (accepted for the calls of a training run only).
inline std::string admin_headers(const std::string& method, const std::string& path, const std::string& body) {
  if (const crypto::KeyPair* k = owner_key()) return "X-Swarm-Owner: " + admin_header_value(*k, method, path, body) + "\r\n";
  if (const crypto::KeyPair* t = trainer_key()) return "X-Swarm-Trainer: " + crypto::hex(t->pk, 32) + "." + admin_header_value(*t, method, path, body) + "\r\n";
  return "";
}
// POST to an owner-only endpoint of the master, signed with this machine's owner key (unsigned if there is none: a swarm that has an owner then answers 401).
inline std::string admin_call(const std::string& hostport, const std::string& path, const std::string& body) { return net::http_call(hostport, "POST", path, body, admin_headers("POST", path, body)); }
struct NonceCache {
  std::mutex mu; std::map<std::string, long> seen;
  bool fresh(const std::string& nonce, long expiry) {   // false if this nonce was used before (a replayed request)
    std::lock_guard<std::mutex> lk(mu); const long t = unix_now();
    for (auto it = seen.begin(); it != seen.end();) it = it->second < t - 120 ? seen.erase(it) : std::next(it);
    return seen.emplace(nonce, expiry).second;
  }
};
inline bool verify_admin(const std::string& owner_pk_hex, const std::string& header, const std::string& method, const std::string& path, const std::string& body, NonceCache& nc, std::string& why) {
  const size_t a = header.find('.'), b = a == std::string::npos ? a : header.find('.', a + 1);
  if (header.empty() || b == std::string::npos) { why = "this needs the owner's credential (X-Swarm-Owner header); sign the request with the owner key"; return false; }
  const long expiry = atol(header.substr(0, a).c_str()); const std::string nonce = header.substr(a + 1, b - a - 1), sig = header.substr(b + 1), t = std::to_string(expiry);
  if (nonce.size() < 8 || nonce.size() > 64) { why = "bad credential"; return false; }
  if (expiry < unix_now() - 5 || expiry > unix_now() + 3600) { why = "the owner's credential has expired (or this machine's clock is off by more than a minute)"; return false; }
  if (!crypto::verify_hex(owner_pk_hex, admin_message(method, path, body, expiry, nonce), sig)) { why = "the owner's signature does not match this swarm's owner key"; return false; }
  if (!nc.fresh(nonce, expiry)) { why = "this signed request was already used"; return false; }
  return true;
}

// A request signed by an allowed TRAINER: "<public key hex>.<expiry>.<nonce>.<signature>", for the paths a training run uses (trainer_may) and only if that key is on the swarm's list.
inline bool verify_trainer(const std::set<std::string>& allowed, const std::string& header, const std::string& method, const std::string& path, const std::string& body, NonceCache& nc, std::string& why) {
  const size_t d = header.find('.'); if (header.empty() || d == std::string::npos) { why = "this needs the owner's credential (X-Swarm-Owner header); sign the request with the owner key"; return false; }
  const std::string pk = header.substr(0, d);
  if (!trainer_may(path)) { why = "a trainer's credential is good for training only: this needs the owner's"; return false; }
  if (!allowed.count(pk)) { why = "this key is not allowed to train this swarm (the owner allows a node with: synczero ctl trainer allow NODE)"; return false; }
  return verify_admin(pk, header.substr(d + 1), method, path, body, nc, why);
}

// ---- leases (bearer, for the trainer's commands to workers and for push) ------------------------------------------------------------------------------------------
inline std::string make_lease(const crypto::KeyPair& owner, long ttl_s) {
  const long exp = unix_now() + ttl_s; return "L1." + std::to_string(exp) + "." + owner.sign_hex("synczero-lease-v1\n" + std::to_string(exp));
}
// A TRAINER's lease: L2.<expiry>.<public key>.<signature>. Workers accept it for the commands of a training run if the key is on the swarm's list - never for push or for the corpus.
inline std::string make_trainer_lease(const crypto::KeyPair& k, long ttl_s) {
  const long exp = unix_now() + ttl_s; const std::string pk = crypto::hex(k.pk, 32); return "L2." + std::to_string(exp) + "." + pk + "." + k.sign_hex("synczero-lease-v2\n" + std::to_string(exp) + "\n" + pk);
}
// A lease for this process's commands, renewed before it runs out; "" if there is no owner key (and no trainer key) here.
inline std::string current_lease() {
  static std::mutex mu; static std::string lease; static long exp = 0; std::lock_guard<std::mutex> lk(mu);
  const crypto::KeyPair* k = owner_key(); const crypto::KeyPair* t = k ? nullptr : trainer_key(); if (!k && !t) return "";
  if (exp - unix_now() < 120) { lease = k ? make_lease(*k, 600) : make_trainer_lease(*t, 600); exp = unix_now() + 600; }
  return lease;
}
inline std::string lease_prefix() { const std::string l = current_lease(); return l.empty() ? "" : "~" + l + " "; }   // goes in front of a command to a worker
struct LeaseCache {
  std::mutex mu; std::unordered_map<std::string, long> ok;
  void clear() { std::lock_guard<std::mutex> lk(mu); ok.clear(); }   // (the list of trainers changed: a lease that was good may not be any more)
  // Is `token` a good credential? The owner's (L1) or a trainer's (L2, key on `trainers`); `trainer_only` says which: a trainer's lease is not enough for everything.
  bool check(const std::string& owner_pk_hex, const std::set<std::string>& trainers, const std::string& token, std::string& why, bool* trainer_only = nullptr) {
    if (trainer_only) *trainer_only = false;
    const bool l2 = token.rfind("L2.", 0) == 0;
    if (!l2 && token.rfind("L1.", 0) != 0) { why = "this needs the owner's credential"; return false; }
    const size_t a = token.find('.', 3); if (a == std::string::npos) { why = "bad credential"; return false; }
    const long expiry = atol(token.substr(3, a - 3).c_str()); const long t = unix_now();
    if (expiry < t - 30) { why = "the credential has expired (or clocks differ by more than a few minutes)"; return false; }
    std::string pk, sig, msg = "synczero-lease-v1\n" + std::to_string(expiry);
    if (l2) {
      const size_t b = token.find('.', a + 1); if (b == std::string::npos) { why = "bad credential"; return false; }
      pk = token.substr(a + 1, b - a - 1); sig = token.substr(b + 1); msg = "synczero-lease-v2\n" + std::to_string(expiry) + "\n" + pk;
      if (!trainers.count(pk)) { why = "this key is not allowed to train this swarm (the owner allows a node with: synczero ctl trainer allow NODE)"; return false; }
      if (trainer_only) *trainer_only = true;
    } else { pk = owner_pk_hex; sig = token.substr(a + 1); }
    { std::lock_guard<std::mutex> lk(mu); auto it = ok.find(token); if (it != ok.end()) return true; }
    if (!crypto::verify_hex(pk, msg, sig)) { why = l2 ? "the trainer's signature does not match its key" : "the owner's signature does not match this swarm's owner key"; return false; }
    std::lock_guard<std::mutex> lk(mu); if (ok.size() > 512) { for (auto it = ok.begin(); it != ok.end();) it = it->second < t ? ok.erase(it) : std::next(it); if (ok.size() > 512) ok.clear(); }
    ok[token] = expiry; return true;
  }
};

// ---- nodes ----------------------------------------------------------------------------------------------------------------------------------------------------
// Every node has a key pair of its own (<dir>/node.key); the leader learns the public key from the node's heartbeat and binds it to the node's ID, so nobody else can speak
// for that ID. A node's operator uses the swarm with
//   a node token  N1.<id>.<expiry>.<signature>  - a bearer made with `synczero token` (Claude Code: ANTHROPIC_AUTH_TOKEN), charged to that node's budget, or
//   the node's gateway: a request that reaches it from THIS machine is vouched for with  X-Swarm-Node: <id>.<time>.<signature>  where the signature covers the address of the
//   gateway's connection to the leader, so it is good for that one connection only.
inline std::string make_node_token(const crypto::KeyPair& k, const std::string& id, long ttl_s) {
  const long exp = unix_now() + ttl_s; return "N1." + id + "." + std::to_string(exp) + "." + k.sign_hex("synczero-node-v1\n" + id + "\n" + std::to_string(exp));
}
inline bool parse_node_token(const std::string& tok, std::string& id, long& expiry, std::string& sig) {   // "N1.<id>.<expiry>.<sig>"
  if (tok.rfind("N1.", 0) != 0) return false; const size_t a = tok.find('.', 3), b = a == std::string::npos ? a : tok.find('.', a + 1); if (b == std::string::npos) return false;
  id = tok.substr(3, a - 3); expiry = atol(tok.substr(a + 1, b - a - 1).c_str()); sig = tok.substr(b + 1); return !id.empty() && id.size() <= 64;
}
inline std::string node_token_message(const std::string& id, long expiry) { return "synczero-node-v1\n" + id + "\n" + std::to_string(expiry); }
inline std::string make_assertion(const crypto::KeyPair& k, const std::string& id, const std::string& conn) {
  const long ts = unix_now(); return id + "." + std::to_string(ts) + "." + k.sign_hex("synczero-gw-v1\n" + id + "\n" + std::to_string(ts) + "\n" + conn);
}
inline bool parse_assertion(const std::string& v, std::string& id, long& ts, std::string& sig) {   // "<id>.<time>.<sig>"
  const size_t a = v.find('.'), b = a == std::string::npos ? a : v.find('.', a + 1); if (b == std::string::npos) return false;
  id = v.substr(0, a); ts = atol(v.substr(a + 1, b - a - 1).c_str()); sig = v.substr(b + 1); return !id.empty() && id.size() <= 64;
}
inline std::string assertion_message(const std::string& id, long ts, const std::string& conn) { return "synczero-gw-v1\n" + id + "\n" + std::to_string(ts) + "\n" + conn; }

}  // namespace swarm::auth
