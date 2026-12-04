// Port forwarding (src/upnp.hpp) against FAKE gateways on loopback - no router is touched: a UPnP gateway (SSDP answer, device description, SOAP) and a NAT-PMP gateway. Checked: discovery, the description
// is parsed, the mapping call carries the right ports, the external address is read, the mapping is removed again; a refusing gateway and a missing gateway give a reason; NAT-PMP maps and unmaps; the Forwarder
// keeps a mapping and takes it away when it stops.
#include <atomic>
#include <cstdio>
#include <thread>
#include "upnp.hpp"
using namespace swarm;
static int fails = 0, checks = 0;
#define CHECK(c, ...) do { checks++; if (!(c)) { fails++; printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

struct FakeIgd {   // SSDP over UDP, the description and SOAP over HTTP, both on ephemeral loopback ports
  int udp = -1, tcp = -1, udp_port = 0, tcp_port = 0; std::atomic<bool> stop{false}; std::thread tu, tt; bool refuse = false;
  std::mutex mu; std::vector<std::string> actions, bodies;
  FakeIgd() {
    udp = ::socket(AF_INET, SOCK_DGRAM, 0); sockaddr_in a{}; a.sin_family = AF_INET; a.sin_addr.s_addr = htonl(INADDR_LOOPBACK); bind(udp, (sockaddr*)&a, sizeof a); socklen_t n = sizeof a; getsockname(udp, (sockaddr*)&a, &n); udp_port = ntohs(a.sin_port); sock::set_timeout_ms(udp, 100);
    tcp = ::socket(AF_INET, SOCK_STREAM, 0); int one = 1; setsockopt(tcp, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one); a.sin_port = 0; bind(tcp, (sockaddr*)&a, sizeof a); listen(tcp, 8); n = sizeof a; getsockname(tcp, (sockaddr*)&a, &n); tcp_port = ntohs(a.sin_port); sock::set_timeout_ms(tcp, 100);
    tu = std::thread([this] { while (!stop) { char b[1024]; sockaddr_in from{}; socklen_t fl = sizeof from; const long k = ::recvfrom(udp, b, sizeof b, 0, (sockaddr*)&from, &fl); if (k <= 0) continue;
        const std::string r = "HTTP/1.1 200 OK\r\nCACHE-CONTROL: max-age=120\r\nLOCATION: http://127.0.0.1:" + std::to_string(tcp_port) + "/rootDesc.xml\r\nST: urn:schemas-upnp-org:device:InternetGatewayDevice:1\r\n\r\n"; ::sendto(udp, r.data(), r.size(), 0, (sockaddr*)&from, fl); } });
    tt = std::thread([this] { while (!stop) { pollfd p = sock::make_poll(tcp, POLLIN); if (sock::poll(&p, 1, 100) <= 0) continue; const int c = ::accept(tcp, nullptr, nullptr); if (c < 0) continue; sock::set_timeout_ms(c, 500);
        std::string req; char b[4096]; for (;;) { const long k = ::recv(c, b, sizeof b, 0); if (k <= 0) break; req.append(b, (size_t)k); const size_t he = req.find("\\r\\n\\r\\n"); (void)he; const size_t h = req.find("\r\n\r\n");
          if (h != std::string::npos) { const std::string cl = upnp::header_value(req.substr(0, h + 2), "content-length"); if (req.size() >= h + 4 + (size_t)atoi(cl.c_str())) break; } }
        std::string body;
        if (req.rfind("GET /rootDesc.xml", 0) == 0) body = "<?xml version=\"1.0\"?><root><device><deviceList><device><deviceList><device><serviceList><service><serviceType>urn:schemas-upnp-org:service:WANIPConnection:1</serviceType><controlURL>/ctl/IPConn</controlURL></service></serviceList></device></deviceList></device></deviceList></device></root>";
        else { const std::string sa = upnp::header_value(req, "soapaction"); { std::lock_guard<std::mutex> lk(mu); actions.push_back(sa); bodies.push_back(req.substr(req.find("\r\n\r\n") + 4)); }
          if (sa.find("GetExternalIPAddress") != std::string::npos) body = "<s:Envelope><s:Body><u:GetExternalIPAddressResponse><NewExternalIPAddress>203.0.113.7</NewExternalIPAddress></u:GetExternalIPAddressResponse></s:Body></s:Envelope>";
          else if (sa.find("AddPortMapping") != std::string::npos) body = refuse ? "<s:Envelope><s:Body><s:Fault><detail><UPnPError><errorCode>718</errorCode><errorDescription>ConflictInMappingEntry</errorDescription></UPnPError></detail></s:Fault></s:Body></s:Envelope>" : "<s:Envelope><s:Body><u:AddPortMappingResponse/></s:Body></s:Envelope>";
          else body = "<s:Envelope><s:Body><u:DeletePortMappingResponse/></s:Body></s:Envelope>"; }
        const std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: text/xml\r\nContent-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body; ::send(c, resp.data(), resp.size(), 0); ::close(c); } });
  }
  ~FakeIgd() { stop = true; tu.join(); tt.join(); ::close(udp); ::close(tcp); }
  int count(const std::string& what) { std::lock_guard<std::mutex> lk(mu); int n = 0; for (auto& a : actions) if (a.find(what) != std::string::npos) n++; return n; }
};
struct FakePmp {   // NAT-PMP: external address and TCP mapping
  int fd = -1, port = 0; std::atomic<bool> stop{false}; std::thread t; std::mutex mu; std::vector<std::string> reqs;
  FakePmp() { fd = ::socket(AF_INET, SOCK_DGRAM, 0); sockaddr_in a{}; a.sin_family = AF_INET; a.sin_addr.s_addr = htonl(INADDR_LOOPBACK); bind(fd, (sockaddr*)&a, sizeof a); socklen_t n = sizeof a; getsockname(fd, (sockaddr*)&a, &n); port = ntohs(a.sin_port); sock::set_timeout_ms(fd, 100);
    t = std::thread([this] { while (!stop) { char b[64]; sockaddr_in from{}; socklen_t fl = sizeof from; const long k = ::recvfrom(fd, b, sizeof b, 0, (sockaddr*)&from, &fl); if (k < 2) continue; const std::string req(b, (size_t)k); { std::lock_guard<std::mutex> lk(mu); reqs.push_back(req); }
        std::string r; if ((unsigned char)req[1] == 0) r = std::string("\0\x80\0\0", 4) + upnp::be32(1000) + std::string("\xc6\x33\x64\x09", 4);   // 198.51.100.9
        else r = std::string("\0", 1) + std::string(1, (char)(0x80 | req[1])) + std::string("\0\0", 2) + upnp::be32(1000) + req.substr(4, 2) + req.substr(6, 2) + req.substr(8, 4);
        ::sendto(fd, r.data(), r.size(), 0, (sockaddr*)&from, fl); } }); }
  ~FakePmp() { stop = true; t.join(); ::close(fd); }
};
int main() {
  { upnp::Igd g; CHECK(upnp::parse_igd("<root><URLBase>http://10.0.0.1:5000/</URLBase><service><serviceType>urn:x:service:Layer3Forwarding:1</serviceType><controlURL>/l3</controlURL></service><service><serviceType>urn:schemas-upnp-org:service:WANPPPConnection:1</serviceType><controlURL>ctl/ppp</controlURL></service></root>", "http://10.0.0.1:5000/d.xml", g)
        && g.control_url == "http://10.0.0.1:5000/ctl/ppp" && g.service_type.find("WANPPPConnection") != std::string::npos, "description parsing: %s", g.control_url.c_str());
    CHECK(!upnp::parse_igd("<root></root>", "http://x/", g), "no service"); }
  {
    FakeIgd igd; upnp::Options o; o.ssdp_host = "127.0.0.1"; o.ssdp_port = igd.udp_port; o.timeout_ms = 800; o.local_ip = "192.168.1.50";
    const upnp::Result r = upnp::map_port(7100, 7100, 3600, o);
    CHECK(r.ok && r.method == "UPnP" && r.external_ip == "203.0.113.7" && r.external_port == 7100, "UPnP mapping: ok=%d %s %s %s", r.ok, r.method.c_str(), r.external_ip.c_str(), r.why.c_str());
    CHECK(igd.count("AddPortMapping") == 1 && igd.count("GetExternalIPAddress") == 1, "the gateway got the calls");
    { std::lock_guard<std::mutex> lk(igd.mu); std::string add; for (size_t i = 0; i < igd.actions.size(); i++) if (igd.actions[i].find("AddPortMapping") != std::string::npos) add = igd.bodies[i];
      CHECK(add.find("<NewExternalPort>7100</NewExternalPort>") != std::string::npos && add.find("<NewInternalPort>7100</NewInternalPort>") != std::string::npos && add.find("<NewInternalClient>192.168.1.50</NewInternalClient>") != std::string::npos
            && add.find("<NewProtocol>TCP</NewProtocol>") != std::string::npos && add.find("<NewLeaseDuration>3600</NewLeaseDuration>") != std::string::npos, "the mapping request: %s", add.c_str()); }
    upnp::unmap_port(r, 7100, o); CHECK(igd.count("DeletePortMapping") == 1, "the mapping is removed again");
    igd.refuse = true; const upnp::Result q = upnp::map_port(7100, 7100, 3600, o); CHECK(!q.ok && q.why.find("718") != std::string::npos, "a refusing gateway gives its reason: %s", q.why.c_str());
  }
  {   // nothing answers: a reason, and not for ever
    upnp::Options o; o.ssdp_host = "127.0.0.1"; o.ssdp_port = 9; o.natpmp_gateway = "127.0.0.1"; o.natpmp_port = 9; o.timeout_ms = 200; const auto t0 = std::chrono::steady_clock::now(); const upnp::Result r = upnp::map_port(7100, 7100, 3600, o);
    CHECK(!r.ok && r.why.find("UPnP") != std::string::npos && r.why.find("NAT-PMP") != std::string::npos, "no gateway: %s", r.why.c_str()); CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(8), "gives up in time");
  }
  {
    FakePmp pmp; upnp::Options o; o.ssdp_host = "127.0.0.1"; o.ssdp_port = 9; o.natpmp_gateway = "127.0.0.1"; o.natpmp_port = pmp.port; o.timeout_ms = 300;
    const upnp::Result r = upnp::map_port(7100, 7100, 0, o);
    CHECK(r.ok && r.method == "NAT-PMP" && r.external_ip == "198.51.100.9" && r.external_port == 7100, "NAT-PMP: ok=%d %s %s %s %d", r.ok, r.method.c_str(), r.external_ip.c_str(), r.why.c_str(), r.external_port);
    upnp::unmap_port(r, 7100, o); { std::lock_guard<std::mutex> lk(pmp.mu); const std::string& last = pmp.reqs.back(); CHECK(last.size() == 12 && last[1] == 2 && last.substr(8, 4) == std::string("\0\0\0\0", 4), "NAT-PMP unmap is a mapping with lifetime 0"); }
  }
  {   // the Forwarder
    FakeIgd igd; upnp::Options o; o.ssdp_host = "127.0.0.1"; o.ssdp_port = igd.udp_port; o.timeout_ms = 800; o.local_ip = "192.168.1.50"; std::mutex mu; std::vector<std::string> said;
    { upnp::Forwarder f(o); f.start({7100, 7101}, [&](const std::string& s) { std::lock_guard<std::mutex> lk(mu); said.push_back(s); }, 3600);
      for (int i = 0; i < 50 && igd.count("AddPortMapping") < 2; i++) std::this_thread::sleep_for(std::chrono::milliseconds(100));
      CHECK(igd.count("AddPortMapping") == 2 && f.external_ip() == "203.0.113.7", "the forwarder maps both ports; external address %s", f.external_ip().c_str()); }   // (the destructor stops it: the mappings go)
    CHECK(igd.count("DeletePortMapping") == 2, "and removes them when it stops: %d", igd.count("DeletePortMapping")); std::lock_guard<std::mutex> lk(mu); CHECK(said.size() >= 4, "it said what it did (%zu lines)", said.size());
  }
  printf("upnp: %d checks, %d failed\n", checks, fails); return fails ? 1 : 0;
}
