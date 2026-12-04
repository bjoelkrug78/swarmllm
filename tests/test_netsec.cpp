// The secure channel on real connections (src/net.hpp over src/secure.hpp): a server that accepts connections the way a node does, clients that speak secure or plain, a man in the middle that flips
// bits, malformed handshakes, many clients at once, and the speed of the encryption.
#include <chrono>
#include <cstdio>
#include <random>
#include <thread>
#include <vector>
#include "../src/net.hpp"
using namespace swarm;
static int fails = 0, checks = 0;
#define CHECK(c) do { checks++; if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

static net::Identity make_id(uint64_t seed) { std::mt19937_64 g(seed); uint8_t xs[32], sd[32], pk[32]; for (int k = 0; k < 32; k++) { xs[k] = (uint8_t)g(); sd[k] = (uint8_t)g(); } crypto::ed25519_pubkey(sd, pk); return net::Identity(xs, sd, pk); }

struct Server {   // echoes every message back with "OK <line>" and the same payload; the first word of the answer says how the caller came (plain / secure) and who it was
  int ls, port; std::atomic<bool> stop{false}; std::thread th; bool allow_plain; net::Identity id; std::atomic<int> accepted{0}, refused{0}, served{0};
  Server(bool plain, const net::Identity& i) : allow_plain(plain), id(i) {
    ls = net::listen_on("127.0.0.1", 0); port = net::bound_port(ls);
    th = std::thread([this] { while (!stop) { pollfd p{}; p.fd = ls; p.events = POLLIN; if (sock::poll(&p, 1, 100) <= 0) continue; int fd = accept(ls, nullptr, nullptr); if (fd < 0) continue;
      std::thread([this, fd] { net::Conn c(fd); net::set_timeout(fd, 3000); const int m = net::secure_accept(c, allow_plain, &id); if (!m) { refused++; return; } accepted++;
        std::string line, payload; while (net::recv_msg(c, line, payload)) { if (!net::send_msg(c, std::string("OK ") + (m == 2 ? "secure " + c.peer.substr(0, 16) : "plain") + " " + line, payload)) break; served++; } }).detach(); } });
  }
  ~Server() { stop = true; th.join(); sock::close(ls); }
};
struct Answer { bool ok = false; std::string line, payload, peer; bool secure = false; };
static Answer ask(int port, const std::string& line, const std::string& payload, bool secure, const net::Identity* id = nullptr) {
  Answer a; int fd = net::dial("127.0.0.1", port, 2000); if (fd < 0) return a; net::Conn c(fd); net::set_timeout(fd, 20000);
  if (secure && !net::secure_connect(c, id)) return a; a.secure = secure; a.peer = c.peer;
  if (!net::send_msg(c, line, payload) || !net::recv_msg(c, a.line, a.payload)) return a; a.ok = true; return a;
}

// a man in the middle: forwards a connection to `target` and flips one bit of the byte at `flip_at` of the stream in one direction (0 = none; dir 0: client -> server, 1: server -> client)
struct Mitm {
  int ls, port, target, dir; long flip_at; std::atomic<bool> stop{false}; std::thread th;
  Mitm(int tgt, int d, long at) : target(tgt), dir(d), flip_at(at) {
    ls = net::listen_on("127.0.0.1", 0); port = net::bound_port(ls);
    th = std::thread([this] { while (!stop) { pollfd p{}; p.fd = ls; p.events = POLLIN; if (sock::poll(&p, 1, 100) <= 0) continue; int a = accept(ls, nullptr, nullptr); if (a < 0) continue; int b = net::dial("127.0.0.1", target, 2000); if (b < 0) { sock::close(a); continue; }
      auto pump = [this](int from, int to, bool flip) { char buf[4096]; long seen = 0; for (;;) { ssize_t n = sock::recv(from, buf, sizeof buf, 0); if (n <= 0) break; if (flip && flip_at > 0 && seen <= flip_at && flip_at < seen + n) buf[flip_at - seen] ^= 0x01; seen += n; if (!net::send_fd(to, buf, (size_t)n)) break; } shutdown(to, sock::kShutRdWr); shutdown(from, sock::kShutRdWr); };
      std::thread t1(pump, a, b, dir == 0), t2(pump, b, a, dir == 1); t1.detach(); t2.detach(); } });
  }
  ~Mitm() { stop = true; th.join(); sock::close(ls); }
};

int main() {
  const net::Identity A = make_id(1), B = make_id(2); const std::string Apk = crypto::hex(A.pk, 32), Bpk = crypto::hex(B.pk, 32);
  CHECK(net::is_loopback("127.0.0.1") && net::is_loopback("127.1.2.3") && net::is_loopback("localhost") && !net::is_loopback("10.0.0.1") && !net::is_loopback("192.168.1.5") && !net::is_loopback("example.org"));
  // ---- a secure round trip: who is who, small and big messages
  { Server s(true, B);
    Answer a = ask(s.port, "HELLO world", "", true, &A); CHECK(a.ok && a.line == "OK secure " + Apk.substr(0, 16) + " HELLO world" && a.peer == Bpk);          // the server saw A's key, the client saw B's
    std::string big(3 * 1000 * 1000 + 17, 0); std::mt19937_64 g(3); for (auto& ch : big) ch = (char)g();
    Answer b = ask(s.port, "BIG", big, true, &A); CHECK(b.ok && b.payload == big);                                                                                 // several records each way
    Answer c = ask(s.port, "EMPTY", "", true, &A); CHECK(c.ok && c.payload.empty());
    Answer p = ask(s.port, "PLAIN", "x", false); CHECK(p.ok && p.line == "OK plain PLAIN" && p.payload == "x");                                                        // plain text, allowed here
    CHECK(s.accepted == 4); }
  // ---- a node that is not on this machine's side of the trust line takes no plain text: it says why and closes
  { Server s(false, B); Answer p = ask(s.port, "PLAIN", "", false); CHECK(p.ok && p.line.rfind("ERR secure", 0) == 0);   // (the answer is the refusal)
    int fd = net::dial("127.0.0.1", s.port, 2000); net::Conn c(fd); net::set_timeout(fd, 3000); net::send_msg(c, "WHO"); std::string l, pl; const bool got = net::recv_msg(c, l, pl);
#ifdef _WIN32
    CHECK(!got || l.rfind("ERR secure", 0) == 0);   // (Windows drops the answer when our send reaches the connection the server has already closed: refused either way)
#else
    CHECK(got && l.rfind("ERR secure", 0) == 0);
#endif
    Answer ok = ask(s.port, "SECURE", "", true, &A); CHECK(ok.ok); CHECK(s.refused >= 2); }
  // ---- a man in the middle: a bit flipped anywhere after the handshake is found; in the handshake itself, the handshake fails
  for (int dir = 0; dir < 2; dir++) for (long at : {5L, 20L, 40L, 100L, 200L, 210L, 300L, 345L, 400L, 530L}) {   // (the streams are about 535 bytes long: the handshake, then one record)
    Server s(true, B); Mitm m(s.port, dir, at); Answer a = ask(m.port, "MESSAGE", std::string(300, 'x'), true, &A); CHECK(!a.ok);   // (the message crosses as one record: a flip in it, or in the handshake before it, ends the call)
  }
  { Server s(true, B); Mitm m(s.port, 0, 0); Answer a = ask(m.port, "MESSAGE", std::string(300, 'x'), true, &A); CHECK(a.ok && a.payload.size() == 300); }   // the same without a flip: through the middle man it works
  // ---- malformed handshakes
  { Server s(true, B);
    { int fd = net::dial("127.0.0.1", s.port, 2000); net::Conn c(fd); net::set_timeout(fd, 3000); c.write("SWRM"); ::shutdown(fd, sock::kShutWr); char b[16]; CHECK(sock::recv(fd, b, sizeof b, 0) <= 0); }          // the beginning of the magic and nothing
    { int fd = net::dial("127.0.0.1", s.port, 2000); net::Conn c(fd); net::set_timeout(fd, 3000); std::string junk(64, 'z'); c.write("SWRMSEC1"); net::frame_send(fd, junk); char b[16]; CHECK(sock::recv(fd, b, sizeof b, 0) <= 0); }   // the magic and garbage
    { int fd = net::dial("127.0.0.1", s.port, 2000); net::Conn c(fd); net::set_timeout(fd, 3000); c.write("SWRMSEC1"); std::string big(2, '\xff'); c.write(big); char b[16]; CHECK(sock::recv(fd, b, sizeof b, 0) <= 0); }   // an absurd length
    Answer a = ask(s.port, "AFTER", "", true, &A); CHECK(a.ok); }                                                                                          // and the server still serves
  // ---- many at once
  { Server s(true, B); std::atomic<int> good{0}; std::vector<std::thread> th; for (int t = 0; t < 24; t++) th.emplace_back([&, t] { net::Identity me = make_id(100 + t); for (int k = 0; k < 15; k++) { Answer a = ask(s.port, "N " + std::to_string(t * 100 + k), std::string(1000 + k, 'a' + t % 26), t % 3 != 0, &me); if (a.ok && a.payload.size() == (size_t)1000 + k) good++; } });
    for (auto& t : th) t.join(); CHECK(good == 24 * 15); }
  // ---- the speed of it
  { Server s(true, B); const std::string blob(8 << 20, 'q'); double mbs[2];
    for (int secure = 0; secure < 2; secure++) { const auto t0 = std::chrono::steady_clock::now(); size_t bytes = 0; for (int k = 0; k < 8; k++) { Answer a = ask(s.port, "SPEED", blob, secure == 1, &A); CHECK(a.ok); bytes += 2 * blob.size(); }
      mbs[secure] = (double)bytes / 1e6 / std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
    printf("speed over loopback: plain %.0f MB/s, secure %.0f MB/s (both directions, one connection per message)\n", mbs[0], mbs[1]); }
  { Server s(true, B); double ms[2]; for (int secure = 0; secure < 2; secure++) { const auto t0 = std::chrono::steady_clock::now(); for (int k = 0; k < 100; k++) { Answer a = ask(s.port, "PING", "", secure == 1, &A); CHECK(a.ok); }
      ms[secure] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 100; }
    printf("a small request on a new connection: plain %.2f ms, secure %.2f ms (the handshake: four X25519 on each side; the identity certificates are checked once and remembered)\n", ms[0], ms[1]); }
  if (fails) { printf("%d of %d network security checks FAILED\n", fails, checks); return 1; }
  printf("net security: %d checks passed\nall net security tests passed\n", checks); return 0;
}
