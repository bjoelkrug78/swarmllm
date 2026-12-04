// Relays (docs/DESIGN.md, "Over the internet"): how a node that cannot be reached from outside - a home computer behind a router - takes part in the swarm.
//
// The node keeps ONE connection OUT to a relay: any node with a public address. Over it (the secure channel, so the relay knows WHICH key it is) the node registers, and the relay tells it when somebody wants
// to talk to it. The address the node gives the swarm is r!<relay host>!<relay port>!<its public key> (net.hpp: relay_address): whoever dials that address (net::dial, so every rpc) connects to the
// relay and asks for the key:
//
//     caller ---- "SWRMRLY1 CONNECT <key>" ---->  relay                                (plain text: it names nobody's secret)
//                                                 relay ---- "INCOMING <token>" --->  node          (over the node's registered, secure connection)
//                                                 relay <---- "SWRMRLY1 ACCEPT <token>" ---- node   (a new connection, opened OUTWARDS by the node)
//     caller <---- "OK" ----  relay  ---- "OK" ---->  node                             and from here the relay only copies bytes between the two connections
//
// What crosses the copy belongs to the caller and the node: the caller starts the secure channel (Noise XX, src/secure.hpp) THROUGH it and checks that the key at the other end is the one in the address,
// so the relay can neither read nor change anything, nor stand in for the node. The relay's cost is bandwidth and a thread pair per stream; it limits both (SYNCZERO_RELAY_MAX).
// Any node can be a relay; it is useful only on a machine that others can reach. The node's side is the Agent.
#pragma once
#include <condition_variable>
#include <functional>
#include <map>
#include <mutex>
#include <sstream>
#include <thread>
#include "net.hpp"

namespace swarm::relay {

inline int max_streams() { static const int v = [] { const char* e = getenv("SYNCZERO_RELAY_MAX"); const int x = e ? atoi(e) : 0; return x > 0 ? x : 256; }(); return v; }   // streams at once through this node
constexpr int kPerNode = 64;          // streams at once to ONE registered node
constexpr int kMaxRegistered = 4096;  // nodes registered at once
inline void keepalive(int fd) {
  int one = 1; sock::setopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof one);
#ifdef TCP_KEEPIDLE
  int idle = 60, intvl = 15, cnt = 4; sock::setopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof idle); sock::setopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sizeof intvl); sock::setopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof cnt);
#endif
}

// ---- the relay's side -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
class Hub {
 public:
  // A node registers over its secure connection (c.peer is its key) and stays: this returns when the connection is gone. The relay answers its pings and, when somebody asks for the node, tells it so here.
  void serve_registration(net::Conn& c) {
    const std::string key = c.peer;
    if (key.size() != 64) { net::send_msg(c, "ERR relay: a registration needs the secure channel (the relay must know whose key it is)"); return; }
    auto reg = std::make_shared<Reg>(); reg->conn = &c;
    { std::lock_guard<std::mutex> lk(mu_); if (regs_.size() >= (size_t)kMaxRegistered && !regs_.count(key)) { net::send_msg(c, "ERR relay: full"); return; } regs_[key] = reg; }   // (a node that reconnects replaces its old registration)
    keepalive(c.fd); net::set_timeout(c.fd, 45000);   // the node pings every 10 s: 45 s of silence means it is gone
    { std::lock_guard<std::mutex> lk(reg->wmu); if (!net::send_msg(c, "OK registered")) { drop(key, reg); return; } }
    fprintf(stderr, "[relay] node %.16s registered (%zu now)\n", key.c_str(), count());
    std::string line, pl;
    while (net::recv_msg(c, line, pl)) if (line == "PING") { std::lock_guard<std::mutex> lk(reg->wmu); if (!net::send_msg(c, "OK PONG")) break; }
    drop(key, reg); fprintf(stderr, "[relay] node %.16s left (%zu now)\n", key.c_str(), count());
  }
  // A plain request that began with the relay magic (already consumed): CONNECT <key> from somebody who wants to reach a node, or ACCEPT <token> from the node's new outbound connection.
  void serve_request(net::Conn& c) {
    std::string line; if (!c.line(line)) return;
    std::istringstream is(line); std::string cmd, arg; is >> cmd >> arg;
    if (cmd == "CONNECT") connect(c, arg); else if (cmd == "ACCEPT") accept(c, arg); else if (cmd == "PUNCH") punch(c, arg); else if (cmd == "PUNCHACK") punch_ack(c, arg); else c.write("ERR relay: unknown request\n");
  }
  std::string stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return "registered=" + std::to_string(regs_.size()) + " streams=" + std::to_string(streams_.load()) + " streams_total=" + std::to_string(streams_total_.load()) + " refused=" + std::to_string(refused_.load()) + " punches=" + std::to_string(punches_.load()) + " bytes=" + std::to_string(bytes_.load());
  }
  size_t count() const { std::lock_guard<std::mutex> lk(mu_); return regs_.size(); }
  unsigned long long bytes() const { return bytes_.load(); }

 private:
  struct Reg { net::Conn* conn = nullptr; std::mutex wmu; bool alive = true; std::atomic<int> streams{0}; };
  struct Pend { std::mutex m; std::condition_variable cv; int fd = -1; bool taken = false; std::string caller_ep, node_ep; };
  mutable std::mutex mu_; std::map<std::string, std::shared_ptr<Reg>> regs_; std::map<std::string, std::shared_ptr<Pend>> pend_;
  std::atomic<int> streams_{0}; std::atomic<unsigned long long> streams_total_{0}, refused_{0}, bytes_{0}, punches_{0};

  void drop(const std::string& key, const std::shared_ptr<Reg>& reg) {
    { std::lock_guard<std::mutex> lk(reg->wmu); reg->alive = false; }   // (nobody writes to this connection after this)
    std::lock_guard<std::mutex> lk(mu_); auto it = regs_.find(key); if (it != regs_.end() && it->second == reg) regs_.erase(it);
  }
  void connect(net::Conn& c, const std::string& key) {
    std::shared_ptr<Reg> reg; { std::lock_guard<std::mutex> lk(mu_); auto it = regs_.find(key); if (it != regs_.end()) reg = it->second; }
    if (!reg) { refused_++; c.write("ERR relay: no node with that key is registered here\n"); return; }
    if (streams_.load() >= max_streams() || reg->streams.load() >= kPerNode) { refused_++; c.write("ERR relay: busy\n"); return; }
    const std::string token = net::random_id(); auto p = std::make_shared<Pend>(); { std::lock_guard<std::mutex> lk(mu_); pend_[token] = p; }
    bool sent = false; { std::lock_guard<std::mutex> lk(reg->wmu); if (reg->alive) sent = net::send_msg(*reg->conn, "INCOMING " + token); }
    int nfd = -1;
    if (sent) { std::unique_lock<std::mutex> lk(p->m); if (p->cv.wait_for(lk, std::chrono::seconds(4), [&] { return p->taken; })) nfd = p->fd; }
    { std::lock_guard<std::mutex> lk(mu_); pend_.erase(token); }
    if (nfd < 0) { refused_++; c.write("ERR relay: the node did not answer\n"); return; }
    net::set_timeout(nfd, 5000); net::send_fd(nfd, "OK\n", 3);   // the node waits for this line before it treats the connection as a caller's
    if (!c.write("OK\n")) { sock::close(nfd); return; }
    streams_++; reg->streams++; streams_total_++;
    splice(c, nfd, c.buf);   // (returns when the stream ends)
    streams_--; reg->streams--;
  }
  // Hole punching: the caller (PUNCH <key>, from the local port it will race from) and the node (PUNCHACK <token>, likewise) each learn the other's address as the relay sees it. The relay does nothing else.
  void punch(net::Conn& c, const std::string& key) {
    std::shared_ptr<Reg> reg; { std::lock_guard<std::mutex> lk(mu_); auto it = regs_.find(key); if (it != regs_.end()) reg = it->second; }
    const std::string ep = net::peer_endpoint(c.fd); if (!reg || ep.empty()) { refused_++; c.write("ERR relay: no node with that key is registered here\n"); return; }
    const std::string token = net::random_id(); auto p = std::make_shared<Pend>(); p->caller_ep = ep; { std::lock_guard<std::mutex> lk(mu_); pend_[token] = p; }
    bool sent = false; { std::lock_guard<std::mutex> lk(reg->wmu); if (reg->alive) sent = net::send_msg(*reg->conn, "PUNCHREQ " + token + " " + ep); }
    bool got = false; if (sent) { std::unique_lock<std::mutex> lk(p->m); got = p->cv.wait_for(lk, std::chrono::seconds(4), [&] { return p->taken; }); }
    std::string node_ep; { std::lock_guard<std::mutex> lk(p->m); node_ep = p->node_ep; } { std::lock_guard<std::mutex> lk(mu_); pend_.erase(token); }
    if (!got) { refused_++; c.write("ERR relay: the node did not answer\n"); return; }
    punches_++; c.write("PEER " + node_ep + "\n");
  }
  void punch_ack(net::Conn& c, const std::string& token) {
    std::shared_ptr<Pend> p; { std::lock_guard<std::mutex> lk(mu_); auto it = pend_.find(token); if (it != pend_.end()) p = it->second; }
    if (!p) { c.write("ERR relay: unknown or late token\n"); return; }
    std::string caller; { std::lock_guard<std::mutex> lk(p->m); if (p->taken) { c.write("ERR relay: token used\n"); return; } p->node_ep = net::peer_endpoint(c.fd); p->taken = true; caller = p->caller_ep; } p->cv.notify_one();
    c.write("PEER " + caller + "\n");
  }
  void accept(net::Conn& c, const std::string& token) {
    std::shared_ptr<Pend> p; { std::lock_guard<std::mutex> lk(mu_); auto it = pend_.find(token); if (it != pend_.end()) p = it->second; }
    if (!p) { c.write("ERR relay: unknown or late token\n"); return; }
    std::lock_guard<std::mutex> lk(p->m); if (p->taken) { c.write("ERR relay: token used\n"); return; }
    p->fd = c.fd; c.fd = -1; p->taken = true; p->cv.notify_one();   // the connection now belongs to the stream that asked for it (Conn's destructor leaves it alone)
  }
  // Copies bytes both ways until one end is done. c: the caller's connection (closed by its owner), nfd: the node's (closed here). first: bytes the caller sent already (none, normally).
  void splice(net::Conn& c, int nfd, const std::string& first) {
    const int a = c.fd; net::set_timeout(a, 0); net::set_timeout(nfd, 0); keepalive(a); keepalive(nfd);
    if (!first.empty() && !net::send_fd(nfd, first.data(), first.size())) { sock::close(nfd); return; }
    auto pump = [this](int from, int to) {
      static thread_local char buf[1 << 16];
      for (;;) { const long n = sock::recv(from, buf, sizeof buf, 0);
#ifndef _WIN32
        if (n < 0 && errno == EINTR) continue;
#endif
        if (n <= 0) break; if (!net::send_fd(to, buf, (size_t)n)) { sock::shutdown_both(from); break; } bytes_ += (unsigned long long)n; }
      sock::shutdown_send(to);   // the end of what this side said reaches the other side; what the other side still says goes on
    };
    std::thread back([&] { pump(nfd, a); });
    pump(a, nfd); back.join(); sock::close(nfd);
  }
};

// ---- the node's side --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
// Keeps a registration with the relay (reconnecting when it breaks) and, for every "INCOMING <token>", opens a connection to the relay and hands it to `serve` as if somebody had connected to the node.
class Agent {
 public:
  Agent(std::string host, int port, std::function<void(int)> serve, std::string relay_key = std::string()) : host_(std::move(host)), port_(port), serve_(std::move(serve)), relay_key_(std::move(relay_key)) {}   // relay_key: the identity key the relay must have (from a join link), else any
  void start() { std::thread([this] { run(); }).detach(); }
  bool registered() const { return registered_.load(); }
 private:
  std::string host_; int port_; std::function<void(int)> serve_; std::string relay_key_; std::atomic<bool> registered_{false};
  void run() {
    int wait = 1;
    for (;;) {
      const bool held = session(); registered_ = false;
      wait = held ? 1 : std::min(wait * 2, 30); std::this_thread::sleep_for(std::chrono::seconds(wait));
    }
  }
  bool session() {   // true if the registration was made (and has now ended)
    const int fd = net::dial_tcp(host_, port_, 3000); if (fd < 0) return false;
    auto c = std::make_shared<net::Conn>(fd); net::set_timeout(fd, 5000); keepalive(fd);
    if (!net::secure_connect(*c, nullptr, relay_key_)) return false;   // (always secure, also towards a relay on this machine: the relay must learn whose key this is)
    if (!net::send_msg(*c, "RELAY REGISTER")) return false;
    std::string line, pl; if (!net::recv_msg(*c, line, pl) || line.rfind("OK", 0) != 0) { static double last = 0; const double t = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); if (t - last > 30) { fprintf(stderr, "[relay] %s:%d refused the registration: %s\n", host_.c_str(), port_, line.c_str()); last = t; } return false; }
    registered_ = true; net::set_timeout(fd, 45000);
    auto stop = std::make_shared<std::pair<std::mutex, std::condition_variable>>(); auto done = std::make_shared<bool>(false); auto wmu = std::make_shared<std::mutex>();
    std::thread pinger([c, stop, done, wmu] {   // the relay drops a registration that has been silent for 45 s: ping every 10
      std::unique_lock<std::mutex> lk(stop->first);
      while (!*done) { if (stop->second.wait_for(lk, std::chrono::seconds(10), [&] { return *done; })) break; std::lock_guard<std::mutex> wl(*wmu); if (!net::send_msg(*c, "PING")) break; }
    });
    while (net::recv_msg(*c, line, pl)) { if (line.rfind("INCOMING ", 0) == 0) std::thread([this, tok = line.substr(9)] { one(tok); }).detach();
      else if (line.rfind("PUNCHREQ ", 0) == 0 && net::punch_enabled() && !getenv("SYNCZERO_TEST_NO_PUNCH")) { std::istringstream ps(line.substr(9)); std::string tok; ps >> tok; std::thread([this, tok] { punch_one(tok); }).detach(); } }
    { std::lock_guard<std::mutex> lk(stop->first); *done = true; } stop->second.notify_all(); sock::shutdown_both(fd); pinger.join();
    return true;
  }
  void punch_one(const std::string& token) {   // a caller wants a direct connection: race from the port the relay saw, serve every connection that comes up (the caller uses one of them)
#ifndef _WIN32
    int pb = 0; const int s0 = net::reuse_socket(0, &pb); if (s0 < 0) return; net::set_timeout(s0, 5000);
    sockaddr_in ra{}; ra.sin_family = AF_INET; ra.sin_port = htons((uint16_t)port_); addrinfo hints{}, *res = nullptr; hints.ai_family = AF_INET; hints.ai_socktype = SOCK_STREAM;
    bool ok = getaddrinfo(host_.c_str(), nullptr, &hints, &res) == 0 && res; if (ok) { ra.sin_addr = ((sockaddr_in*)res->ai_addr)->sin_addr; freeaddrinfo(res); }
    std::string ln; ok = ok && ::connect(s0, (sockaddr*)&ra, sizeof ra) == 0; const std::string req = std::string(net::kRelayMagic) + " PUNCHACK " + token + "\n";
    ok = ok && net::send_fd(s0, req.data(), req.size()) && net::read_line_fd(s0, ln) && ln.rfind("PEER ", 0) == 0;
    if (ok) net::punch_race(pb, ln.substr(5), 3000, false, [this](int fd) { std::thread([this, fd] { net::set_timeout(fd, 5000); keepalive(fd); try { serve_(fd); } catch (std::exception& e) { fprintf(stderr, "[relay] %s\n", e.what()); } }).detach(); });
    ::close(s0);
#else
    (void)token;
#endif
  }
  void one(const std::string& token) {   // the relay holds a caller for the node: open the node's side of the stream, then serve it like any connection
    const int fd = net::dial_tcp(host_, port_, 3000); if (fd < 0) return;
    net::set_timeout(fd, 5000); const std::string req = std::string(net::kRelayMagic) + " ACCEPT " + token + "\n"; std::string ln;
    if (!net::send_fd(fd, req.data(), req.size()) || !net::read_line_fd(fd, ln) || ln != "OK") { sock::close(fd); return; }
    keepalive(fd); try { serve_(fd); } catch (std::exception& e) { fprintf(stderr, "[relay] %s\n", e.what()); }   // (serve_ owns the fd now)
  }
};

}  // namespace swarm::relay
