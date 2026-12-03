// A client that waits for a slow answer (src/net.hpp http_call and rpc with a long timeout): the server answers after 2 seconds; the client must get the answer, not give up early. (On Windows the first versions of the
// socket layer lost such answers.) Also: a request/reply on a plain connection whose answer takes 1 s, and the timeout really is a timeout (a server that never answers: the client gives up after about a second).
#include <chrono>
#include <cstdio>
#include <thread>
#include "../src/net.hpp"
using namespace swarm;
static int fails = 0, checks = 0;
#define CHECK(c) do { checks++; if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static double secs(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }
int main() {
  int ls = net::listen_on("127.0.0.1", 0); const int port = net::bound_port(ls); std::atomic<int> mode{0}; std::atomic<bool> stop{false};
  std::thread srv([&] { while (!stop) { pollfd p = sock::make_poll(ls, POLLIN); if (sock::poll(&p, 1, 100) <= 0) continue; int c = accept(ls, nullptr, nullptr); if (c < 0) continue;
      std::thread([c, &mode] { net::Conn cn(c); net::set_timeout(c, 5000); char b[4096]; std::string req; while (req.find("\r\n\r\n") == std::string::npos) { long n = sock::recv(c, b, sizeof b, 0); if (n <= 0) return; req.append(b, (size_t)n); }
        if (mode == 1) std::this_thread::sleep_for(std::chrono::seconds(2)); if (mode == 2) { std::this_thread::sleep_for(std::chrono::seconds(4)); return; }
        const std::string body = "{\"ok\":true}"; cn.write("HTTP/1.1 200 OK\r\nContent-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body); }).detach(); } });
  const std::string addr = "127.0.0.1:" + std::to_string(port);
  { mode = 0; auto t0 = std::chrono::steady_clock::now(); std::string r = net::http_call(addr, "POST", "/x", "{}"); CHECK(r == "{\"ok\":true}"); printf("an immediate answer: %.2f s\n", secs(t0)); }
  { mode = 1; auto t0 = std::chrono::steady_clock::now(); std::string r; try { r = net::http_call(addr, "POST", "/x", "{}"); } catch (std::exception& e) { printf("exception: %s\n", e.what()); }
    const double s = secs(t0); printf("an answer after 2 s: got '%s' after %.2f s (last status: %s)\n", r.c_str(), s, net::last_http_status().c_str()); CHECK(r == "{\"ok\":true}" && s > 1.8 && s < 6); }
  { mode = 2; int fd = net::dial("127.0.0.1", port, 1000); net::Conn c(fd); net::set_timeout(fd, 1000); auto t0 = std::chrono::steady_clock::now(); c.write("GET / HTTP/1.1\r\nHost: x\r\n\r\n"); std::string l; const bool got = c.line(l); const double s = secs(t0);
    printf("a server that never answers, timeout 1 s: gave up after %.2f s\n", s); CHECK(!got && s > 0.8 && s < 3); }
#ifdef _WIN32
  // where does an early failure come from? the same wait, three ways (printed, not checked): a plain blocking client, our dial() with a plain recv, and dial() with a poll before it
  { mode = 1; auto t0 = std::chrono::steady_clock::now();
    int s1 = (int)socket(AF_INET, SOCK_STREAM, 0); sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons((uint16_t)port); inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    int cr = connect(s1, (sockaddr*)&a, sizeof a); const char* rq = "GET / HTTP/1.1\r\nHost: x\r\n\r\n"; long sn = ::send(s1, rq, (int)strlen(rq), 0); char b[256]; long n = ::recv(s1, b, sizeof b, 0);
    printf("A raw blocking client: connect %d, send %ld, recv %ld after %.2f s (error %d)\n", cr, sn, n, secs(t0), n < 0 ? sock::last_error() : 0); sock::close(s1); }
  { mode = 1; auto t0 = std::chrono::steady_clock::now(); int fd = net::dial("127.0.0.1", port, 1000); const char* rq = "GET / HTTP/1.1\r\nHost: x\r\n\r\n"; long sn = ::send(fd, rq, (int)strlen(rq), 0); char b[256]; long n = ::recv(fd, b, sizeof b, 0);
    printf("B dial() then a plain recv (no timeouts of ours): send %ld, recv %ld after %.2f s (error %d)\n", sn, n, secs(t0), n < 0 ? sock::last_error() : 0); sock::close(fd); }
  { mode = 1; auto t0 = std::chrono::steady_clock::now(); int fd = net::dial("127.0.0.1", port, 1000); int e1 = sock::last_error(); const char* rq = "GET / HTTP/1.1\r\nHost: x\r\n\r\n"; ::send(fd, rq, (int)strlen(rq), 0);
    WSAPOLLFD pf{}; pf.fd = (SOCKET)fd; pf.events = POLLIN; int pr = WSAPoll(&pf, 1, 5000); printf("C dial() then WSAPoll(POLLIN, 5 s): returned %d, revents %d after %.2f s (error before: %d)\n", pr, (int)pf.revents, secs(t0), e1); sock::close(fd); }
#endif
  stop = true; srv.join(); sock::close(ls);
  if (fails) { printf("%d of %d http-wait checks FAILED\n", fails, checks); return 1; }
  printf("http wait: %d checks passed\nall http-wait tests passed\n", checks); return 0;
}
