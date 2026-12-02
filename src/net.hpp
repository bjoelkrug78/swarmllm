// Tiny TCP toolkit: blocking sockets with timeouts and a line+payload message framing.
//   message = "<text line>[ #<n>]\n" followed by n raw payload bytes
#pragma once
#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <atomic>
#include <string>

namespace swarm::net {

inline void nodelay(int fd) { int one = 1; setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one); }  // small RPCs must not wait for delayed ACKs
inline void set_timeout(int fd, int ms) {
  timeval tv{ms / 1000, (ms % 1000) * 1000};
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv); setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
}
inline int dial(const std::string& host, int port, int timeout_ms) {
  addrinfo hints{}, *res = nullptr; hints.ai_family = AF_INET; hints.ai_socktype = SOCK_STREAM;
  if (getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &res) || !res) return -1;
  int fd = socket(res->ai_family, res->ai_socktype, 0);
  fcntl(fd, F_SETFL, O_NONBLOCK);
  int r = connect(fd, res->ai_addr, res->ai_addrlen), err = 0;
  if (r < 0 && errno == EINPROGRESS) {
    pollfd p{fd, POLLOUT, 0};
    if (poll(&p, 1, timeout_ms) <= 0) err = 1;
    else { socklen_t l = sizeof err; getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &l); }
  } else if (r < 0) err = 1;
  freeaddrinfo(res);
  if (err) { close(fd); return -1; }
  fcntl(fd, F_SETFL, 0); set_timeout(fd, 10000); return fd;
}
inline int listen_on(const std::string& host, int port) {
  int s = socket(AF_INET, SOCK_STREAM, 0), one = 1;
  setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(port);
  if (inet_pton(AF_INET, host.c_str(), &a.sin_addr) != 1) a.sin_addr.s_addr = INADDR_ANY;
  if (bind(s, (sockaddr*)&a, sizeof a) < 0 || listen(s, 64) < 0) { close(s); return -1; }
  return s;
}

// 128 random bits as 32 hex characters (/dev/urandom, falling back to std::random_device): node identities, swarm identities.
inline std::string random_id() {
  unsigned char b[16]; FILE* u = fopen("/dev/urandom", "rb"); size_t got = u ? fread(b, 1, 16, u) : 0; if (u) fclose(u);
  if (got != 16) { std::random_device rd; for (auto& x : b) x = (unsigned char)rd(); }
  char h[33]; for (int i = 0; i < 16; i++) snprintf(h + 2 * i, 3, "%02x", b[i]); return h;
}
// The port a bound socket really listens on (after listen_on(host, 0) the OS has chosen one).
inline int bound_port(int fd) { sockaddr_in a{}; socklen_t l = sizeof a; return getsockname(fd, (sockaddr*)&a, &l) == 0 ? ntohs(a.sin_port) : -1; }
// The local IPv4 address this machine would use to reach host:port ("" if there is no route). A UDP connect sends no packet.
inline std::string local_address_towards(const std::string& host, int port) {
  addrinfo hints{}, *res = nullptr; hints.ai_family = AF_INET; hints.ai_socktype = SOCK_DGRAM;
  if (getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &res) || !res) return "";
  std::string out; int s = socket(AF_INET, SOCK_DGRAM, 0);
  if (s >= 0 && connect(s, res->ai_addr, res->ai_addrlen) == 0) { sockaddr_in a{}; socklen_t l = sizeof a; char b[INET_ADDRSTRLEN]; if (getsockname(s, (sockaddr*)&a, &l) == 0 && inet_ntop(AF_INET, &a.sin_addr, b, sizeof b)) out = b; }
  if (s >= 0) close(s);
  freeaddrinfo(res); return out;
}
// How a node identity is shown to people. Workers get a random 128-bit ID (32 hex characters) that nobody wants to read in a table:
// show its first 8 characters. Nodes started with an explicit --name are shown as they are. The full ID stays the key everywhere else.
inline bool is_node_id(const std::string& id) { return id.size() == 32 && std::all_of(id.begin(), id.end(), [](unsigned char c) { return std::isxdigit(c); }); }
inline std::string disp(const std::string& id) { return is_node_id(id) ? id.substr(0, 8) : id; }

struct Conn {  // owns the fd
  int fd; std::string buf;
  explicit Conn(int f) : fd(f) { nodelay(f); }
  Conn(const Conn&) = delete;
  ~Conn() { if (fd >= 0) ::close(fd); }
  bool fill() { char t[65536]; ssize_t n = recv(fd, t, sizeof t, 0); if (n <= 0) return false; buf.append(t, n); return true; }
  bool line(std::string& out) {
    size_t p;
    while ((p = buf.find('\n')) == std::string::npos) if (!fill() || buf.size() > (1 << 20)) return false;
    out = buf.substr(0, p); buf.erase(0, p + 1); if (!out.empty() && out.back() == '\r') out.pop_back(); return true;
  }
  bool exact(std::string& out, size_t n) { while (buf.size() < n) if (!fill()) return false; out = buf.substr(0, n); buf.erase(0, n); return true; }
  bool write(const std::string& s) {
    for (size_t o = 0; o < s.size();) { ssize_t n = send(fd, s.data() + o, s.size() - o, MSG_NOSIGNAL); if (n <= 0) return false; o += n; }
    return true;
  }
};
inline bool send_msg(Conn& c, const std::string& line, const std::string& payload = {}) {
  std::string m = line; if (!payload.empty()) m += " #" + std::to_string(payload.size());
  m += '\n'; m += payload;  // one write: header and payload in the same segment(s)
  return c.write(m);
}
inline bool recv_msg(Conn& c, std::string& line, std::string& payload) {
  if (!c.line(line)) return false;
  payload.clear(); auto p = line.rfind(" #");
  if (p != std::string::npos) { size_t n = strtoul(line.c_str() + p + 2, nullptr, 10); line.resize(p); if (n && !c.exact(payload, n)) return false; }
  return true;
}
struct Reply { bool ok = false; std::string line, payload; };
inline std::atomic<unsigned long long> rpc_tx{0}, rpc_rx{0};   // bytes this process has sent / received through rpc() (the trainer reports them: how much it relays)
inline Reply rpc(const std::string& host, int port, const std::string& line, const std::string* payload = nullptr, int connect_ms = 1000, int io_ms = 20000) {
  int fd = dial(host, port, connect_ms); if (fd < 0) return {false, "connect failed", ""};
  Conn c(fd); set_timeout(fd, io_ms);
  if (!send_msg(c, line, payload ? *payload : std::string())) return {false, "send failed", ""};
  rpc_tx += line.size() + (payload ? payload->size() : 0);
  Reply r; if (!recv_msg(c, r.line, r.payload)) { r.line = "recv failed"; return r; }
  rpc_rx += r.line.size() + r.payload.size();
  r.ok = r.line.rfind("OK", 0) == 0; return r;
}

// One blocking HTTP/1.1 request to "host:port"; returns the response body. Throws if the server cannot be reached.
inline std::string http_call(const std::string& hostport, const std::string& method, const std::string& path, const std::string& body = "", const std::string& extra_headers = "") {
  auto c = hostport.find(':'); if (c == std::string::npos) throw std::runtime_error("expected HOST:PORT, got '" + hostport + "'");
  int fd = dial(hostport.substr(0, c), atoi(hostport.c_str() + c + 1), 1500);
  if (fd < 0) throw std::runtime_error("cannot connect to " + hostport);
  Conn cn(fd); set_timeout(fd, 60000);
  cn.write(method + " " + path + " HTTP/1.1\r\nHost: x\r\n" + extra_headers + "Content-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body);
  while (cn.fill()) {}
  auto p = cn.buf.find("\r\n\r\n"); std::string out = p == std::string::npos ? cn.buf : cn.buf.substr(p + 4);
  const size_t sp = cn.buf.find(' '); const int code = sp == std::string::npos ? 0 : atoi(cn.buf.c_str() + sp + 1);
  if (code == 401 || code == 403 || code == 429) {   // refused: say why (other error statuses carry a JSON body that callers read themselves)
    std::string msg = out; const size_t m = out.find("\"message\":\""); if (m != std::string::npos) { const size_t e = out.find('"', m + 11); msg = out.substr(m + 11, e == std::string::npos ? std::string::npos : e - m - 11); }
    throw std::runtime_error("HTTP " + std::to_string(code) + ": " + msg);
  }
  return out;
}

}  // namespace swarm::net
