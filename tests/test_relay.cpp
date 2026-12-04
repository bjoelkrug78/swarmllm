// The relay (src/relay.hpp) on real sockets, in one process: a relay (Hub) behind a listening port, a node (Agent) that registers with it and serves what comes through, callers that dial the node's relay address.
// Checks: a request reaches the node through the relay and is answered; the caller talks to the node's KEY (secure channel through the relay); a key that nobody registered is refused; a caller that expects another key
// than the one at the end of the stream refuses to talk (a relay cannot put another node in the place of the one asked for); streams are counted; many at once.
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>
#ifdef _WIN32
#include <stdlib.h>
#define setenv(k, v, o) _putenv_s(k, v)
#endif
#include "../src/net.hpp"
#include "../src/relay.hpp"
using namespace swarm;
static int fails = 0, checks = 0;
#define CHECK(c) do { checks++; if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

int main() {
  setenv("SYNCZERO_SECURE", "always", 1);   // (everything on loopback too, as between machines)
  relay::Hub hub; const int ls = net::listen_on("127.0.0.1", 0), port = net::bound_port(ls); std::atomic<bool> stop{false};
  std::thread acc([&] { while (!stop) { pollfd p{}; p.fd = ls; p.events = POLLIN; if (sock::poll(&p, 1, 100) <= 0) continue; int fd = accept(ls, nullptr, nullptr); if (fd < 0) continue;
    std::thread([&, fd] { net::Conn c(fd); net::set_timeout(fd, 5000); const int k = net::accept_kind(c); if (k == 0) return; if (k == 3) { hub.serve_request(c); return; }
      std::string line, pl; if (!net::recv_msg(c, line, pl)) return; if (line == "RELAY REGISTER") hub.serve_registration(c); else net::send_msg(c, "ERR what"); }).detach(); } });
  // the node: registers with the relay, answers every request "OK node:<line>" (in the secure channel, like a worker)
  relay::Agent agent("127.0.0.1", port, [&](int fd) { net::Conn c(fd); net::set_timeout(fd, 5000); if (!net::accept_kind(c)) return; std::string line, pl; while (net::recv_msg(c, line, pl)) net::send_msg(c, "OK node:" + line, pl); });
  agent.start(); for (int i = 0; i < 100 && !agent.registered(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(50));
  CHECK(agent.registered()); CHECK(hub.count() == 1);
  const std::string nodekey = crypto::hex(net::identity().pk, 32); const std::string addr = net::relay_address("127.0.0.1", port, nodekey);
  CHECK(net::relayed(addr)); { std::string rh, pk; int rp = 0; CHECK(net::relay_parts(addr, rh, rp, pk) && rh == "127.0.0.1" && rp == port && pk == nodekey); }
  // 1) a request through the relay, answered by the node; the key at the other end is the node's
  { auto r = net::rpc(addr, port, "HELLO there", nullptr, 2000, 5000); CHECK(r.ok); CHECK(r.line == "OK node:HELLO there"); }
  { const std::string big(300000, 'x'); auto r = net::rpc(addr, port, "BIG", &big, 2000, 10000); CHECK(r.ok && r.payload == big); }   // (a payload of several records, through two connections and a copy)
  // 2) a key nobody registered: refused at the relay
  { const std::string other = net::relay_address("127.0.0.1", port, std::string(64, 'a')); auto r = net::rpc(other, port, "HELLO", nullptr, 2000, 5000); CHECK(!r.ok); CHECK(net::dial(other, port, 2000) < 0); }
  // 3) a caller that expects another key than the one it reaches (what a malicious relay would cause) does not go on: connect by hand to the registered key, then ask for a different identity
  { const int fd = net::dial(addr, port, 2000); CHECK(fd >= 0); if (fd >= 0) { net::Conn c(fd); net::set_timeout(fd, 3000); CHECK(!net::secure_connect(c, nullptr, std::string(64, 'b'))); } }
  { const int fd = net::dial(addr, port, 2000); CHECK(fd >= 0); if (fd >= 0) { net::Conn c(fd); net::set_timeout(fd, 3000); CHECK(net::secure_connect(c, nullptr, nodekey)); CHECK(c.peer == nodekey); } }
  // 4) many at once
  { std::atomic<int> good{0}; std::vector<std::thread> v; for (int i = 0; i < 40; i++) v.emplace_back([&, i] { auto r = net::rpc(addr, port, "N" + std::to_string(i), nullptr, 3000, 8000); if (r.ok && r.line == "OK node:N" + std::to_string(i)) good++; }); for (auto& t : v) t.join(); CHECK(good == 40); }
  // 5) connections are kept: 50 requests one after the other need a handful of streams, not 50
  { const std::string before = hub.stats(); auto total = [](const std::string& s) { const size_t p = s.find("streams_total="); return p == std::string::npos ? -1L : atol(s.c_str() + p + 14); };
    const unsigned long long hits0 = net::pool_hits.load(); for (int i = 0; i < 50; i++) { auto r = net::rpc(addr, port, "SEQ " + std::to_string(i), nullptr, 2000, 5000); CHECK(r.ok && r.line == "OK node:SEQ " + std::to_string(i)); }
    CHECK(total(hub.stats()) - total(before) <= 4); CHECK(net::pool_hits.load() - hits0 >= 45); }
  const std::string st = hub.stats(); printf("relay: %s\n", st.c_str()); CHECK(st.find("registered=1") != std::string::npos); CHECK(st.find("refused=") != std::string::npos);
  stop = true; acc.join(); sock::close(ls);
  printf("relay: %d checks, %d failed\n", checks, fails); if (fails == 0) puts("all relay tests passed"); fflush(stdout); _exit(fails ? 1 : 0);   // (the agent's threads run for ever)
}
