// A stable HTTP endpoint for the swarm (docs/DESIGN.md, "Without a central master", option B): every connection is forwarded to the CURRENT leader's API, so
// a client (Claude Code, the SDKs, curl) keeps one address while leaders come and go. A new connection after a failover simply reaches the new leader.
// Layer 4 with a peek at the request line: nothing is buffered, so streaming (SSE) works as it does against the leader, and the leader's API serves one
// request per connection, so the first line is the only one that matters. A gateway is meant to be the public address of the MODEL: /admin/ is refused
// unless allowed (the dashboard and status stay reachable).
#pragma once
#include <poll.h>
#include <sys/socket.h>

#include <atomic>
#include <functional>
#include <string>
#include <thread>
#include "net.hpp"

namespace swarm {

class Gateway {
 public:
  using Resolver = std::function<std::string(bool refresh)>;   // the leader's API address "host:port" ("" if unknown); refresh = the cached one did not work
  Gateway(Resolver r, bool allow_admin) : resolve_(std::move(r)), allow_admin_(allow_admin) {}
  int port() const { return port_.load(); }
  std::atomic<long> forwarded{0}, refused{0}, unreachable{0};

  // Blocks (call it from a thread). Returns false if it cannot listen.
  bool run(const std::string& host, int port) {
    int ls = net::listen_on(host, port); if (ls < 0) return false;
    port_ = net::bound_port(ls);
    for (;;) { int c = accept(ls, nullptr, nullptr); if (c >= 0) std::thread([this, c] { try { serve(c); } catch (...) {} close(c); }).detach(); }
  }

 private:
  Resolver resolve_; bool allow_admin_; std::atomic<int> port_{0};

  static bool send_all(int fd, const char* p, size_t n) { while (n) { ssize_t w = send(fd, p, n, MSG_NOSIGNAL); if (w <= 0) return false; p += w; n -= (size_t)w; } return true; }
  static void reply(int fd, int code, const char* what, const std::string& body) {
    const std::string r = "HTTP/1.1 " + std::to_string(code) + " " + what + "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
    send_all(fd, r.data(), r.size());
  }
  void serve(int c) {
    net::set_timeout(c, 10000);
    std::string head; char buf[65536];
    while (head.find('\n') == std::string::npos && head.size() < 16384) { ssize_t n = recv(c, buf, sizeof buf, 0); if (n <= 0) return; head.append(buf, (size_t)n); }
    const size_t sp1 = head.find(' '), sp2 = head.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) { reply(c, 400, "Bad Request", "{\"error\":\"not an HTTP request\"}"); return; }
    const std::string path = head.substr(sp1 + 1, sp2 - sp1 - 1);
    if (!allow_admin_ && path.rfind("/admin/", 0) == 0) { refused++; reply(c, 403, "Forbidden", "{\"error\":\"the admin endpoints are not available through a gateway\"}"); return; }
    int b = -1;
    for (int attempt = 0; attempt < 2 && b < 0; attempt++) {
      const std::string addr = resolve_(attempt > 0); const size_t col = addr.rfind(':'); if (addr.empty() || col == std::string::npos) continue;
      b = net::dial(addr.substr(0, col), atoi(addr.c_str() + col + 1), 1500);
    }
    if (b < 0) { unreachable++; reply(c, 503, "Service Unavailable", "{\"error\":\"the swarm has no reachable leader right now\"}"); return; }
    net::set_timeout(b, 600000); net::set_timeout(c, 600000); forwarded++;
    if (!send_all(b, head.data(), head.size())) { close(b); return; }
    pollfd p[2] = {{c, POLLIN, 0}, {b, POLLIN, 0}}; bool open[2] = {true, true};
    while (open[0] || open[1]) {
      if (poll(p, 2, 600000) <= 0) break;
      for (int i = 0; i < 2; i++) {
        if (!open[i] || !(p[i].revents & (POLLIN | POLLHUP | POLLERR))) continue;
        ssize_t n = recv(p[i].fd, buf, sizeof buf, 0);
        if (n <= 0) { open[i] = false; p[i].fd = -1; shutdown(i == 0 ? b : c, SHUT_WR); }   // that side is done: tell the other
        else if (!send_all(i == 0 ? b : c, buf, (size_t)n)) { open[0] = open[1] = false; }
      }
    }
    close(b);
  }
};

}  // namespace swarm
