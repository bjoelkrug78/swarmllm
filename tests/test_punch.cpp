// Hole punching (src/net.hpp punch_race / try_punch, src/relay.hpp PUNCH): on loopback there is no NAT, so what is tested is the machinery: the relay tells both ends the other's address, both race from the same
// local port (listening and connecting at once, TCP simultaneous open), a direct connection comes up, the secure channel runs over it and the key at the other end is the node's - and the relay carried NO stream. When the
// node does not take part (an old program), the caller gives up after its time, the relay path serves as before, and the failure is remembered (the next call does not wait).
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>
#include "../src/net.hpp"
#include "../src/relay.hpp"
using namespace swarm;
static int fails = 0, checks = 0;
#define CHECK(c) do { checks++; if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static long total(const std::string& s, const char* k) { const size_t p = s.find(k); return p == std::string::npos ? -1L : atol(s.c_str() + p + strlen(k)); }
int main() {
  setenv("SYNCZERO_SECURE", "always", 1); setenv("SYNCZERO_PUNCH", "1", 1);
  relay::Hub hub; const int ls = net::listen_on("127.0.0.1", 0), port = net::bound_port(ls); std::atomic<bool> stop{false};
  std::thread acc([&] { while (!stop) { pollfd p{}; p.fd = ls; p.events = POLLIN; if (sock::poll(&p, 1, 100) <= 0) continue; int fd = accept(ls, nullptr, nullptr); if (fd < 0) continue;
    std::thread([&, fd] { net::Conn c(fd); net::set_timeout(fd, 5000); const int k = net::accept_kind(c); if (k == 0) return; if (k == 3) { hub.serve_request(c); return; }
      std::string line, pl; if (!net::recv_msg(c, line, pl)) return; if (line == "RELAY REGISTER") hub.serve_registration(c); else net::send_msg(c, "ERR what"); }).detach(); } });
  relay::Agent agent("127.0.0.1", port, [&](int fd) { net::Conn c(fd); net::set_timeout(fd, 5000); if (!net::accept_kind(c)) return; std::string line, pl; while (net::recv_msg(c, line, pl)) net::send_msg(c, "OK node:" + line, pl); });
  agent.start(); for (int i = 0; i < 100 && !agent.registered(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(50)); CHECK(agent.registered());
  const std::string nodekey = crypto::hex(net::identity().pk, 32), addr = net::relay_address("127.0.0.1", port, nodekey);
  // 1) a connection by hole punching: answered by the node, with the node's key, and the relay carried no stream
  { const auto t0 = std::chrono::steady_clock::now(); auto r = net::rpc(addr, port, "HELLO punched", nullptr, 3000, 8000); const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    CHECK(r.ok); CHECK(r.line == "OK node:HELLO punched"); printf("  first call through a punched connection: %.2f s\n", s); }
  { const std::string st = hub.stats(); CHECK(total(st, "punches=") >= 1); CHECK(total(st, "streams_total=") == 0); printf("  relay: %s\n", st.c_str()); }
  { const int fd = net::dial(addr, port, 2000); CHECK(fd >= 0); if (fd >= 0) { net::Conn c(fd); net::set_timeout(fd, 3000); CHECK(net::secure_connect(c, nullptr, nodekey)); CHECK(c.peer == nodekey); }
    const int fd2 = net::dial(addr, port, 2000); CHECK(fd2 >= 0); if (fd2 >= 0) { net::Conn c(fd2); net::set_timeout(fd2, 3000); CHECK(!net::secure_connect(c, nullptr, std::string(64, 'b'))); } }   // (a different key than the node's is refused over a punched connection too)
  { const std::string big(300000, 'x'); auto r = net::rpc(addr, port, "BIG", &big, 2000, 10000); CHECK(r.ok && r.payload == big); }
  { std::atomic<int> good{0}; std::vector<std::thread> v; for (int i = 0; i < 12; i++) v.emplace_back([&, i] { auto r = net::rpc(addr, port, "N" + std::to_string(i), nullptr, 3000, 8000); if (r.ok && r.line == "OK node:N" + std::to_string(i)) good++; }); for (auto& t : v) t.join(); CHECK(good == 12); }
  CHECK(total(hub.stats(), "streams_total=") == 0);   // (still no stream through the relay)
  // 2) a node that does not take part: the caller waits its time once, then the relay serves, and the failure is remembered
  setenv("SYNCZERO_TEST_NO_PUNCH", "1", 1);   // (the node now ignores the request, like a program that does not know it)
  { const auto t0 = std::chrono::steady_clock::now(); const int fd = net::dial(addr, port, 2000); const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    CHECK(fd >= 0); CHECK(s > 3.0 && s < 9.0); printf("  a node that does not take part: the caller waited %.1f s, then the relay served\n", s);
    if (fd >= 0) { net::Conn c(fd); net::set_timeout(fd, 3000); CHECK(net::secure_connect(c, nullptr, nodekey)); } }
  CHECK(total(hub.stats(), "streams_total=") == 1);
  { const auto t0 = std::chrono::steady_clock::now(); const int fd = net::dial(addr, port, 2000); const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); CHECK(fd >= 0); CHECK(s < 1.0); printf("  the failure is remembered: the next call took %.2f s\n", s); if (fd >= 0) ::close(fd); }
  stop = true; acc.join(); sock::close(ls);
  printf("punch: %d checks, %d failed\n", checks, fails); if (fails == 0) puts("all punch tests passed"); fflush(stdout); _exit(fails ? 1 : 0);
}
