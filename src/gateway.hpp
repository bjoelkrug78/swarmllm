// A stable HTTP endpoint for the swarm (docs/DESIGN.md, "Without a central master", option B): every connection is forwarded to the CURRENT leader's API, so
// a client (Claude Code, the SDKs, curl) keeps one address while leaders come and go. A new connection after a failover simply reaches the new leader.
// Layer 4 with a peek at the request line: nothing is buffered, so streaming (SSE) works as it does against the leader, and the leader's API serves one
// request per connection, so the first line is the only one that matters. A gateway is meant to be the public address of the MODEL: /admin/ is refused
// unless allowed (the dashboard and status stay reachable).
#pragma once
#include <poll.h>
#include <strings.h>
#include <netinet/in.h>
#include <arpa/inet.h>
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
  // A signer makes the value of an "X-Swarm-Node" header from the address of the connection to the leader ("" = none): the node vouches that the request comes from ITS operator.
  using Signer = std::function<std::string(const std::string& conn)>;
  Gateway(Resolver r, bool allow_admin, Signer sign = nullptr) : resolve_(std::move(r)), allow_admin_(allow_admin), sign_(std::move(sign)) {}
  int port() const { return port_.load(); }
  std::atomic<long> forwarded{0}, refused{0}, unreachable{0};

  // Blocks (call it from a thread). Returns false if it cannot listen.
  bool run(const std::string& host, int port) {
    int ls = net::listen_on(host, port); if (ls < 0) return false;
    port_ = net::bound_port(ls);
    for (;;) {
      int c = accept(ls, nullptr, nullptr); if (c < 0) continue;
      if (active_.load() >= 512) { static const char kBusy[] = "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"; send_all(c, kBusy, sizeof kBusy - 1); close(c); continue; }   // (a flood must not exhaust this node)
      active_++; std::thread([this, c] { try { serve(c); } catch (...) {} close(c); active_--; }).detach();
    }
  }

 private:
  Resolver resolve_; bool allow_admin_; Signer sign_; std::atomic<int> port_{0}, active_{0};
  static bool loopback(int fd) { sockaddr_in a{}; socklen_t l = sizeof a; return getpeername(fd, (sockaddr*)&a, &l) == 0 && a.sin_family == AF_INET && (ntohl(a.sin_addr.s_addr) >> 24) == 127; }
  static std::string local_addr(int fd) { sockaddr_in a{}; socklen_t l = sizeof a; char ip[INET_ADDRSTRLEN] = ""; if (getsockname(fd, (sockaddr*)&a, &l) != 0) return ""; inet_ntop(AF_INET, &a.sin_addr, ip, sizeof ip); return std::string(ip) + ":" + std::to_string(ntohs(a.sin_port)); }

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
    {   // Who is asking? A client may not claim to be a node: drop any such header it sent. A request from THIS machine is its operator's: the node signs for it (bound to this
      // very connection, so it cannot be replayed on another), and the leader charges the request to this node's budget.
      for (size_t pos = head.find('\n'); pos != std::string::npos && pos + 1 < head.size();) {
        const size_t e = head.find('\n', pos + 1); const std::string ln = head.substr(pos + 1, (e == std::string::npos ? head.size() : e + 1) - pos - 1);
        if (ln.size() > 13 && strncasecmp(ln.c_str(), "x-swarm-node:", 13) == 0) { head.erase(pos + 1, ln.size()); continue; }
        pos = e; }
      if (sign_ && loopback(c)) { const std::string v = sign_(local_addr(b)); const size_t nl = head.find('\n'); if (!v.empty() && nl != std::string::npos) head.insert(nl + 1, "X-Swarm-Node: " + v + "\r\n"); }
    }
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
