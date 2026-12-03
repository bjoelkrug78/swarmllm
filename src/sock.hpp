// Sockets, in one place (docs/DESIGN.md, "Windows"). On Linux every function here is the POSIX call it wraps; on Windows it is the Winsock one (a socket is not a file descriptor there: it is closed with
// closesocket, read with recv, its options take char pointers and milliseconds, there is no MSG_NOSIGNAL, no SO_REUSEPORT, and poll is WSAPoll).
#pragma once
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

namespace swarm::sock {
inline pollfd make_poll(int fd, short events) { pollfd p{}; p.fd = fd; p.events = events; return p; }
#ifdef _WIN32
inline int start() { WSADATA w; return WSAStartup(MAKEWORD(2, 2), &w); }
inline const int started = start();   // (an inline variable: once, before main, in every program that includes this)
constexpr int kNoSignal = 0, kShutWr = SD_SEND, kShutRdWr = SD_BOTH;
// Timeouts. SO_RCVTIMEO / SO_SNDTIMEO did not do what they are set to on Windows (a receive that was given 60 s failed with WSAETIMEDOUT after 30-90 ms: tests/test_httpwait.cpp), so a socket's timeout is kept here and
// every receive and send first WAITS for the socket (WSAPoll) for that long; a timeout is reported as WSAETIMEDOUT like the real option would.
inline std::mutex& timeout_mu() { static std::mutex m; return m; }
inline std::unordered_map<int, int>& timeouts() { static std::unordered_map<int, int> t; return t; }
inline int timeout_of(int fd) { std::lock_guard<std::mutex> lk(timeout_mu()); auto it = timeouts().find(fd); return it == timeouts().end() ? 0 : it->second; }
inline int close(int fd) { { std::lock_guard<std::mutex> lk(timeout_mu()); timeouts().erase(fd); } return closesocket((SOCKET)fd); }
inline bool wait_for(int fd, short events) {   // true: ready (or no timeout set); false: timed out (WSAETIMEDOUT) or failed
  const int ms = timeout_of(fd); if (ms <= 0) return true;
  WSAPOLLFD p{}; p.fd = (SOCKET)fd; p.events = events; const int r = WSAPoll(&p, 1, ms);
  if (r == 0) { WSASetLastError(WSAETIMEDOUT); return false; } return r > 0;
}
inline long recv(int fd, void* b, size_t n, int fl) { if (!wait_for(fd, POLLIN)) return -1; return ::recv((SOCKET)fd, (char*)b, (int)(n > (1u << 30) ? (1u << 30) : n), fl); }
inline long send(int fd, const void* b, size_t n, int fl) { if (!wait_for(fd, POLLOUT)) return -1; return ::send((SOCKET)fd, (const char*)b, (int)(n > (1u << 18) ? (1u << 18) : n), fl); }   // (at most 256 KB at a time: the wait is repeated)
inline int setopt(int fd, int level, int opt, const void* v, int len) { return ::setsockopt((SOCKET)fd, level, opt, (const char*)v, len); }
inline void set_nonblocking(int fd, bool on) { u_long m = on ? 1 : 0; ioctlsocket((SOCKET)fd, FIONBIO, &m); }
inline int poll(pollfd* p, int n, int ms) { return WSAPoll(p, (ULONG)n, ms); }
inline bool connect_pending() { return WSAGetLastError() == WSAEWOULDBLOCK; }
inline int pending_error(int fd) { int e = 0; int l = sizeof e; getsockopt((SOCKET)fd, SOL_SOCKET, SO_ERROR, (char*)&e, &l); return e; }
inline int last_error() { return WSAGetLastError(); }   // (10054: the other end reset the connection; 10053: aborted; 10060: timed out)   // the result of a connect that was started without waiting
inline void set_timeout_ms(int fd, int ms) { std::lock_guard<std::mutex> lk(timeout_mu()); if (ms > 0) timeouts()[fd] = ms; else timeouts().erase(fd); }
inline void reuse_addr(int) {}   // (on Windows SO_REUSEADDR lets another program take the port: a listener must not ask for it)
inline void reuse_port(int) {}
inline void sleep_us(unsigned us) { Sleep((us + 999) / 1000); }
#else
constexpr int kNoSignal = MSG_NOSIGNAL, kShutWr = SHUT_WR, kShutRdWr = SHUT_RDWR;
inline int close(int fd) { return ::close(fd); }
inline long recv(int fd, void* b, size_t n, int fl) { return ::recv(fd, b, n, fl); }
inline long send(int fd, const void* b, size_t n, int fl) { return ::send(fd, b, n, fl); }
inline int setopt(int fd, int level, int opt, const void* v, int len) { return ::setsockopt(fd, level, opt, v, (socklen_t)len); }
inline void set_nonblocking(int fd, bool on) { fcntl(fd, F_SETFL, on ? O_NONBLOCK : 0); }
inline int poll(pollfd* p, int n, int ms) { return ::poll(p, (nfds_t)n, ms); }
inline bool connect_pending() { return errno == EINPROGRESS; }
inline int pending_error(int fd) { int e = 0; socklen_t l = sizeof e; getsockopt(fd, SOL_SOCKET, SO_ERROR, &e, &l); return e; }
inline int last_error() { return errno; }
inline void set_timeout_ms(int fd, int ms) { timeval tv{ms / 1000, (ms % 1000) * 1000}; setopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv); setopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv); }
inline void reuse_addr(int fd) { int one = 1; setopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one); }
inline void reuse_port(int fd) { int one = 1; setopt(fd, SOL_SOCKET, SO_REUSEPORT, &one, sizeof one); }
inline void sleep_us(unsigned us) { usleep(us); }
#endif
}  // namespace swarm::sock
