// Asking the home router to forward a port (docs/DESIGN.md, "Joining without a relay"). A node behind a router is reachable by others only if the router sends traffic for one of its ports to it. Most routers can be
// asked to do that: UPnP IGD (SSDP discovery on 239.255.255.250:1900, then SOAP calls to the router's control URL) and NAT-PMP (RFC 6886: a small UDP exchange with the default gateway on port 5351).
// ON BY DEFAULT for a node that others should reach; `--no-upnp` turns it off. The node says what it opened, renews the mapping before it expires, and takes it away when it stops. The traffic that comes through
// the port is the node's own protocol, which is authenticated and encrypted end to end (src/secure.hpp): an open port exposes that, not files.
// Everything is testable without a router: Options says where the gateway is (tests/test_upnp.cpp runs fake gateways on loopback).
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "net.hpp"
#ifndef _WIN32
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#include <fstream>
#include <sstream>
#endif

namespace swarm {
namespace upnp {

struct Options {
  std::string ssdp_host = "239.255.255.250"; int ssdp_port = 1900;   // where the M-SEARCH goes (tests: a unicast fake)
  std::string natpmp_gateway;                int natpmp_port = 5351; // empty: the default gateway of this machine
  int timeout_ms = 2000;                                              // per step
  std::string local_ip;                                               // empty: the address this machine uses to reach the gateway
  std::string description = "synczero";
};
struct Result { bool ok = false; std::string method, external_ip, why, control_url, service_type; int external_port = 0; };

// ---- small helpers (also used by the tests) ---------------------------------------------------------------------------------------------------------------------------------------------------------
inline std::string xml_tag(const std::string& x, const std::string& tag, size_t from = 0, size_t* end = nullptr) {   // the text of the first <tag>...</tag> at or after `from`
  const std::string o = "<" + tag + ">", c = "</" + tag + ">"; const size_t a = x.find(o, from); if (a == std::string::npos) return ""; const size_t b = x.find(c, a + o.size()); if (b == std::string::npos) return "";
  if (end) *end = b + c.size(); return x.substr(a + o.size(), b - a - o.size());
}
inline std::string header_value(const std::string& resp, const std::string& name) {   // case-insensitive header of an SSDP / HTTP response
  std::string low = resp; for (auto& c : low) c = (char)tolower((unsigned char)c); std::string key = "\n" + name + ":"; for (auto& c : key) c = (char)tolower((unsigned char)c);
  const size_t p = low.find(key); if (p == std::string::npos) return ""; const size_t e = resp.find('\r', p + key.size()); std::string v = resp.substr(p + key.size(), (e == std::string::npos ? resp.size() : e) - p - key.size());
  size_t a = v.find_first_not_of(" \t"); return a == std::string::npos ? "" : v.substr(a);
}
// "http://HOST:PORT/path" -> host:port and path
inline bool split_url(const std::string& url, std::string& hostport, std::string& path) {
  if (url.rfind("http://", 0) != 0) return false; const size_t s = url.find('/', 7); hostport = url.substr(7, s == std::string::npos ? std::string::npos : s - 7); path = s == std::string::npos ? "/" : url.substr(s);
  if (hostport.find(':') == std::string::npos) hostport += ":80"; return !hostport.empty();
}
// What the description of a gateway says: the control URL of its WANIPConnection / WANPPPConnection service.
struct Igd { std::string control_url, service_type; };
inline bool parse_igd(const std::string& xml, const std::string& location, Igd& out) {
  std::string base, path; split_url(location, base, path); const std::string urlbase = xml_tag(xml, "URLBase");
  size_t pos = 0, end = 0;
  for (;;) {
    const size_t a = xml.find("<service>", pos); if (a == std::string::npos) return false; const size_t b = xml.find("</service>", a); if (b == std::string::npos) return false;
    const std::string svc = xml.substr(a, b - a); const std::string type = xml_tag(svc, "serviceType", 0, &end); const std::string ctl = xml_tag(svc, "controlURL");
    pos = b + 10;
    if ((type.find("WANIPConnection") != std::string::npos || type.find("WANPPPConnection") != std::string::npos) && !ctl.empty()) {
      out.service_type = type; out.control_url = ctl.rfind("http://", 0) == 0 ? ctl : (urlbase.empty() ? "http://" + base : (urlbase.back() == '/' ? urlbase.substr(0, urlbase.size() - 1) : urlbase)) + (ctl[0] == '/' ? "" : "/") + ctl; return true; }
  }
}
inline std::string soap(const std::string& service, const std::string& action, const std::string& args) {
  return "<?xml version=\"1.0\"?>\r\n<s:Envelope xmlns:s=\"http://schemas.xmlsoap.org/soap/envelope/\" s:encodingStyle=\"http://schemas.xmlsoap.org/soap/encoding/\"><s:Body><u:" + action + " xmlns:u=\"" + service + "\">" + args + "</u:" + action + "></s:Body></s:Envelope>\r\n";
}

#ifdef _WIN32
// (not on Windows yet: the node then relies on a relay or a port that the user opened)
inline Result map_port(int, int, int, const Options& = {}) { Result r; r.why = "port forwarding by UPnP / NAT-PMP is not available in this build"; return r; }
inline void unmap_port(const Result&, int, const Options& = {}) {}
#else
inline int udp_socket(int timeout_ms) { int fd = ::socket(AF_INET, SOCK_DGRAM, 0); if (fd >= 0) sock::set_timeout_ms(fd, timeout_ms); return fd; }
inline bool resolve(const std::string& host, int port, sockaddr_in& a) { std::memset(&a, 0, sizeof a); a.sin_family = AF_INET; a.sin_port = htons((uint16_t)port); return inet_pton(AF_INET, host.c_str(), &a.sin_addr) == 1; }
// The address this machine uses to reach `host` (connect() on a UDP socket sends nothing).
inline std::string local_address_towards(const std::string& host, int port) {
  sockaddr_in a; if (!resolve(host, port ? port : 9, a)) return ""; const int fd = ::socket(AF_INET, SOCK_DGRAM, 0); if (fd < 0) return "";
  std::string r; if (::connect(fd, (sockaddr*)&a, sizeof a) == 0) { sockaddr_in l{}; socklen_t n = sizeof l; if (::getsockname(fd, (sockaddr*)&l, &n) == 0) { char b[INET_ADDRSTRLEN]; if (inet_ntop(AF_INET, &l.sin_addr, b, sizeof b)) r = b; } }
  ::close(fd); return r;
}
// The default gateway (Linux: /proc/net/route).
inline std::string default_gateway() {
  std::ifstream f("/proc/net/route"); std::string line; std::getline(f, line);
  while (std::getline(f, line)) { std::istringstream is(line); std::string iface, dest, gw; if (is >> iface >> dest >> gw && dest == "00000000") { unsigned v = (unsigned)strtoul(gw.c_str(), nullptr, 16); char b[INET_ADDRSTRLEN]; in_addr ia; ia.s_addr = v; if (inet_ntop(AF_INET, &ia, b, sizeof b)) return b; } }
  return "";
}

// ---- NAT-PMP -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
inline bool natpmp_exchange(const std::string& gw, int port, const std::string& req, std::string& resp, int timeout_ms) {
  sockaddr_in a; if (!resolve(gw, port, a)) return false; const int fd = udp_socket(timeout_ms); if (fd < 0) return false;
  bool ok = false; for (int attempt = 0; attempt < 2 && !ok; attempt++) {   // (RFC 6886 retries; two tries are enough here)
    if (::sendto(fd, req.data(), req.size(), 0, (sockaddr*)&a, sizeof a) < 0) break; char buf[64]; const long n = ::recv(fd, buf, sizeof buf, 0); if (n >= 8) { resp.assign(buf, (size_t)n); ok = true; } }
  ::close(fd); return ok;
}
inline std::string be16(int v) { char b[2] = {(char)(v >> 8), (char)v}; return std::string(b, 2); }
inline std::string be32(uint32_t v) { char b[4] = {(char)(v >> 24), (char)(v >> 16), (char)(v >> 8), (char)v}; return std::string(b, 4); }
inline int rd16(const std::string& s, size_t o) { return ((unsigned char)s[o] << 8) | (unsigned char)s[o + 1]; }
inline Result natpmp_map(int internal_port, int external_port, int lifetime_s, const Options& o) {
  Result r; r.method = "NAT-PMP"; const std::string gw = o.natpmp_gateway.empty() ? default_gateway() : o.natpmp_gateway; if (gw.empty()) { r.why = "no default gateway found"; return r; }
  std::string resp;
  if (!natpmp_exchange(gw, o.natpmp_port, std::string("\0\0", 2), resp, o.timeout_ms) || resp.size() < 12 || rd16(resp, 2) != 0) { r.why = "the gateway " + gw + " does not answer NAT-PMP"; return r; }
  char ipb[INET_ADDRSTRLEN]; in_addr ia; std::memcpy(&ia, resp.data() + 8, 4); inet_ntop(AF_INET, &ia, ipb, sizeof ipb); r.external_ip = ipb;
  const std::string req = std::string("\0\2\0\0", 4) + be16(internal_port) + be16(external_port) + be32((uint32_t)lifetime_s);   // opcode 2: TCP
  if (!natpmp_exchange(gw, o.natpmp_port, req, resp, o.timeout_ms) || resp.size() < 16) { r.why = "the gateway " + gw + " did not answer the mapping request"; return r; }
  if (rd16(resp, 2) != 0) { r.why = "the gateway " + gw + " refused the mapping (result code " + std::to_string(rd16(resp, 2)) + ")"; return r; }
  r.external_port = rd16(resp, 10); r.ok = true; return r;
}

// ---- UPnP IGD ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
inline std::vector<std::string> ssdp_locations(const Options& o) {
  std::vector<std::string> out; const int fd = udp_socket(o.timeout_ms); if (fd < 0) return out; sockaddr_in a; if (!resolve(o.ssdp_host, o.ssdp_port, a)) { ::close(fd); return out; }
  for (const char* st : {"urn:schemas-upnp-org:device:InternetGatewayDevice:1", "urn:schemas-upnp-org:service:WANIPConnection:1"}) {
    const std::string req = std::string("M-SEARCH * HTTP/1.1\r\nHOST: 239.255.255.250:1900\r\nMAN: \"ssdp:discover\"\r\nMX: 1\r\nST: ") + st + "\r\n\r\n";
    ::sendto(fd, req.data(), req.size(), 0, (sockaddr*)&a, sizeof a);
    const auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count() < o.timeout_ms) {
      char buf[2048]; const long n = ::recv(fd, buf, sizeof buf - 1, 0); if (n <= 0) break; const std::string resp(buf, (size_t)n); const std::string loc = header_value(resp, "location");
      if (!loc.empty() && std::find(out.begin(), out.end(), loc) == out.end()) out.push_back(loc);
    }
    if (!out.empty()) break;
  }
  ::close(fd); return out;
}
inline Result upnp_map(int internal_port, int external_port, int lease_s, const Options& o) {
  Result r; r.method = "UPnP";
  const auto locs = ssdp_locations(o); if (locs.empty()) { r.why = "no UPnP gateway answered"; return r; }
  for (auto& loc : locs) {
    std::string hp, path; if (!split_url(loc, hp, path)) continue; Igd igd;
    try { if (!parse_igd(net::http_call(hp, "GET", path), loc, igd)) continue; } catch (std::exception&) { continue; }
    std::string chp, cpath; if (!split_url(igd.control_url, chp, cpath)) continue;
    const std::string hdr = "Content-Type: text/xml; charset=\"utf-8\"\r\nSOAPAction: \"" + igd.service_type + "#";
    auto call = [&](const std::string& action, const std::string& args) { return net::http_call(chp, "POST", cpath, soap(igd.service_type, action, args), hdr + action + "\"\r\n"); };
    try {
      const std::string ipr = call("GetExternalIPAddress", ""); r.external_ip = xml_tag(ipr, "NewExternalIPAddress");
      const std::string lip = o.local_ip.empty() ? local_address_towards(chp.substr(0, chp.find(':')), atoi(chp.c_str() + chp.find(':') + 1)) : o.local_ip;
      const std::string add = call("AddPortMapping", "<NewRemoteHost></NewRemoteHost><NewExternalPort>" + std::to_string(external_port) + "</NewExternalPort><NewProtocol>TCP</NewProtocol><NewInternalPort>" + std::to_string(internal_port) +
                                   "</NewInternalPort><NewInternalClient>" + lip + "</NewInternalClient><NewEnabled>1</NewEnabled><NewPortMappingDescription>" + o.description + "</NewPortMappingDescription><NewLeaseDuration>" + std::to_string(lease_s) + "</NewLeaseDuration>");
      if (add.find("AddPortMappingResponse") == std::string::npos) { r.why = "the gateway refused the mapping" + (xml_tag(add, "errorCode").empty() ? std::string() : " (UPnP error " + xml_tag(add, "errorCode") + ": " + xml_tag(add, "errorDescription") + ")"); continue; }
      r.external_port = external_port; r.ok = true; r.control_url = igd.control_url; r.service_type = igd.service_type; return r;
    } catch (std::exception& e) { r.why = std::string("talking to the gateway failed: ") + e.what(); }
  }
  if (r.why.empty()) r.why = "no usable gateway description"; return r;
}
inline void upnp_unmap(const Result& m, int external_port, const Options&) {
  std::string chp, cpath; if (!split_url(m.control_url, chp, cpath)) return;
  try { net::http_call(chp, "POST", cpath, soap(m.service_type, "DeletePortMapping", "<NewRemoteHost></NewRemoteHost><NewExternalPort>" + std::to_string(external_port) + "</NewExternalPort><NewProtocol>TCP</NewProtocol>"),
                       "Content-Type: text/xml; charset=\"utf-8\"\r\nSOAPAction: \"" + m.service_type + "#DeletePortMapping\"\r\n"); } catch (std::exception&) {}
}

// One mapping, for a port of this node: UPnP first, NAT-PMP if that finds nothing. lease_s 0: until removed (some routers refuse it: then 3600).
inline Result map_port(int internal_port, int external_port, int lease_s, const Options& o = {}) {
  Result r = upnp_map(internal_port, external_port, lease_s, o); if (r.ok) return r;
  const std::string why1 = r.why; Result n = natpmp_map(internal_port, external_port, lease_s ? lease_s : 3600, o); if (n.ok) return n;
  n.why = "UPnP: " + why1 + "; NAT-PMP: " + n.why; return n;
}
inline void unmap_port(const Result& m, int internal_port, const Options& o = {}) {
  if (!m.ok) return;
  if (m.method == "UPnP") upnp_unmap(m, m.external_port, o);
  else { const std::string gw = o.natpmp_gateway.empty() ? default_gateway() : o.natpmp_gateway; std::string resp; natpmp_exchange(gw, o.natpmp_port, std::string("\0\2\0\0", 4) + be16(internal_port) + be16(0) + be32(0), resp, o.timeout_ms); }   // lifetime 0 removes it
}
#endif

// What a node keeps: mappings for some ports, renewed before they expire and removed at the end.
class Forwarder {
 public:
  explicit Forwarder(Options o = {}) : o_(std::move(o)) {}
  ~Forwarder() { stop(); }
  // Starts a thread that maps `ports` (internal = external port) and keeps them mapped. `say` gets a line for the node's log whenever something changes.
  void start(std::vector<int> ports, std::function<void(const std::string&)> say, int lease_s = 3600) {
    ports_ = std::move(ports); say_ = std::move(say); lease_ = lease_s; stop_ = false;
    th_ = std::thread([this] {
      std::vector<Result> have(ports_.size()); std::vector<bool> told(ports_.size(), false);
      while (!stop_) {
        for (size_t i = 0; i < ports_.size() && !stop_; i++) {
          Result r = map_port(ports_[i], ports_[i], lease_, o_);
          if (r.ok) { have[i] = r; { std::lock_guard<std::mutex> lk(mu_); ext_ip_ = r.external_ip; } if (!told[i]) { told[i] = true; say_("port " + std::to_string(ports_[i]) + " is forwarded by the router (" + r.method + "): " + r.external_ip + ":" + std::to_string(r.external_port)); } }
          else if (!told[i]) { told[i] = true; say_("port " + std::to_string(ports_[i]) + " could not be forwarded (" + r.why + "): others reach this node through a relay, or you open the port on the router yourself"); }
        }
        for (int s = 0; s < lease_ / 2 && !stop_; s++) std::this_thread::sleep_for(std::chrono::seconds(1));   // renewed at half the lease
        mapped_ = have;
      }
      for (size_t i = 0; i < ports_.size(); i++) if (have[i].ok) { unmap_port(have[i], ports_[i], o_); say_("port " + std::to_string(ports_[i]) + ": the router's mapping was removed"); }
    });
  }
  void stop() { stop_ = true; if (th_.joinable()) th_.join(); }
  std::string external_ip() { std::lock_guard<std::mutex> lk(mu_); return ext_ip_; }
 private:
  Options o_; std::vector<int> ports_; std::function<void(const std::string&)> say_; int lease_ = 3600; std::atomic<bool> stop_{true}; std::thread th_; std::mutex mu_; std::string ext_ip_; std::vector<Result> mapped_;
};

}  // namespace upnp
}  // namespace swarm
