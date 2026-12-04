// A stable HTTP endpoint for the swarm (docs/DESIGN.md, "Without a central master", option B): every connection is forwarded to the CURRENT leader's API, so
// a client (Claude Code, the SDKs, curl) keeps one address while leaders come and go. A new connection after a failover simply reaches the new leader.
// Layer 4 with a peek at the request line: nothing is buffered, so streaming (SSE) works as it does against the leader, and the leader's API serves one
// request per connection, so the first line is the only one that matters. A gateway is meant to be the public address of the MODEL: /admin/ is refused
// unless allowed (the dashboard and status stay reachable).
#pragma once
#include <strings.h>

#include <atomic>
#include <functional>
#include <string>
#include <thread>
#include "sock.hpp"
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
      if (active_.load() >= 512) { static const char kBusy[] = "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"; send_all(c, kBusy, sizeof kBusy - 1); sock::close(c); continue; }   // (a flood must not exhaust this node)
      active_++; std::thread([this, c] { try { serve(c); } catch (...) {} sock::close(c); active_--; }).detach();
    }
  }

 private:
  Resolver resolve_; bool allow_admin_; Signer sign_; std::atomic<int> port_{0}, active_{0};
  static std::string peer_ip(int fd) { sockaddr_in a{}; socklen_t l = sizeof a; char ip[INET_ADDRSTRLEN] = ""; if (getpeername(fd, (sockaddr*)&a, &l) == 0) inet_ntop(AF_INET, &a.sin_addr, ip, sizeof ip); return ip; }
  // The client is on THIS machine: it connected over loopback, or to one of this machine's own addresses (a connection to your own address is answered from that same address).
  static bool same_machine(int fd) {
    sockaddr_in p{}, l{}; socklen_t pl = sizeof p, ll = sizeof l;
    if (getpeername(fd, (sockaddr*)&p, &pl) != 0 || getsockname(fd, (sockaddr*)&l, &ll) != 0 || p.sin_family != AF_INET) return false;
    return (ntohl(p.sin_addr.s_addr) >> 24) == 127 || p.sin_addr.s_addr == l.sin_addr.s_addr;
  }
  static std::string local_addr(int fd) { sockaddr_in a{}; socklen_t l = sizeof a; char ip[INET_ADDRSTRLEN] = ""; if (getsockname(fd, (sockaddr*)&a, &l) != 0) return ""; inet_ntop(AF_INET, &a.sin_addr, ip, sizeof ip); return std::string(ip) + ":" + std::to_string(ntohs(a.sin_port)); }

  static bool send_all(int fd, const char* p, size_t n) { while (n) { ssize_t w = sock::send(fd, p, n, sock::kNoSignal); if (w <= 0) return false; p += w; n -= (size_t)w; } return true; }
  static void reply(int fd, int code, const char* what, const std::string& body) {
    const std::string r = "HTTP/1.1 " + std::to_string(code) + " " + what + "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
    send_all(fd, r.data(), r.size());
  }
  void serve(int c) {
    net::set_timeout(c, 10000);
    std::string head; char buf[65536]; size_t hend = std::string::npos;
    // The WHOLE head is read before anything is forwarded (up to the blank line, as the leader's own parser does): what is added or removed below must apply to every header the leader will see.
    while ((hend = head.find("\r\n\r\n")) == std::string::npos && head.size() < 16384) { ssize_t n = sock::recv(c, buf, sizeof buf, 0); if (n <= 0) return; head.append(buf, (size_t)n); }
    if (hend == std::string::npos || hend > 16384) { reply(c, 431, "Request Header Fields Too Large", "{\"error\":\"the request head is too large\"}"); return; }
    const size_t sp1 = head.find(' '), sp2 = head.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) { reply(c, 400, "Bad Request", "{\"error\":\"not an HTTP request\"}"); return; }
    const std::string path = head.substr(sp1 + 1, sp2 - sp1 - 1);
    if (!net::api_public_ok(peer_ip(c), head.substr(0, sp1), path)) { refused++; reply(c, 403, "Forbidden", "{\"error\":\"from outside this network only what other nodes need is served here: the dashboard and the chat API are for this machine and your local network (SYNCZERO_API_PUBLIC=open opens them)\"}"); return; }
    if (!allow_admin_ && path.rfind("/admin/", 0) == 0) { refused++; reply(c, 403, "Forbidden", "{\"error\":\"the admin endpoints are not available through a gateway\"}"); return; }
    int b = -1;
    for (int attempt = 0; attempt < 2 && b < 0; attempt++) {
      const std::string addr = resolve_(attempt > 0); const size_t col = addr.rfind(':'); if (addr.empty() || col == std::string::npos) continue;
      b = net::dial(addr.substr(0, col), atoi(addr.c_str() + col + 1), 1500);
    }
    if (b < 0) { unreachable++; reply(c, 503, "Service Unavailable", "{\"error\":\"the swarm has no reachable leader right now\"}"); return; }
    net::set_timeout(b, 600000); net::set_timeout(c, 600000); forwarded++;
    {   // Who is asking? A client may not claim to be a node, or to be somewhere it is not: drop every such header it sent (only in the head: the body is not touched). A request from THIS
      // machine is its operator's: the node signs for it (bound to this very connection, so it cannot be replayed on another), and the leader charges the request to this node's budget.
      std::string h = head.substr(0, hend + 2); const std::string rest = head.substr(hend + 2);   // h: the request line and the headers, each line ending in CRLF; rest: the blank line and what has arrived of the body
      for (size_t pos = h.find('\n'); pos != std::string::npos && pos + 1 < h.size();) {
        const size_t e = h.find('\n', pos + 1); const std::string ln = h.substr(pos + 1, (e == std::string::npos ? h.size() : e + 1) - pos - 1);
        if ((ln.size() > 13 && strncasecmp(ln.c_str(), "x-swarm-node:", 13) == 0) || (ln.size() > 15 && strncasecmp(ln.c_str(), "x-swarm-client:", 15) == 0)) { h.erase(pos + 1, ln.size()); continue; }
        pos = e; }
      const bool here = same_machine(c); const size_t nl = h.find('\n');
      h.insert(nl + 1, "X-Swarm-Client: " + (here ? std::string("127.0.0.1") : peer_ip(c)) + "\r\n");   // where the request really came from: the leader trusts "this machine" only if it really did
      if (sign_ && here) { const std::string v = sign_(local_addr(b)); if (!v.empty()) h.insert(nl + 1, "X-Swarm-Node: " + v + "\r\n"); }
      head = h + rest;
    }
    if (!send_all(b, head.data(), head.size())) { sock::close(b); return; }
    pollfd p[2] = {sock::make_poll(c, POLLIN), sock::make_poll(b, POLLIN)}; bool open[2] = {true, true};
    while (open[0] || open[1]) {
      if (sock::poll(p, 2, 600000) <= 0) break;
      for (int i = 0; i < 2; i++) {
        if (!open[i] || !(p[i].revents & (POLLIN | POLLHUP | POLLERR))) continue;
        ssize_t n = sock::recv(p[i].fd, buf, sizeof buf, 0);
        if (n <= 0) { open[i] = false; p[i].fd = -1; shutdown(i == 0 ? b : c, sock::kShutWr); }   // that side is done: tell the other
        else if (!send_all(i == 0 ? b : c, buf, (size_t)n)) { open[0] = open[1] = false; }
      }
    }
    sock::close(b);
  }
};

}  // namespace swarm
