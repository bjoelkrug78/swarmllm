// A fake home router for tests/upnp_demo.sh: answers SSDP, serves the UPnP device description, takes SOAP calls (GetExternalIPAddress, AddPortMapping, DeletePortMapping) and logs every one to a file.
// Usage: fake_gateway LOGFILE EXTERNAL_IP   - prints "ssdp=PORT" and runs until it is killed. Nothing here touches a real network device: it listens on loopback only.
#include <atomic>
#include <cstdio>
#include <fstream>
#include <thread>
#include "upnp.hpp"
using namespace swarm;
int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: fake_gateway LOGFILE EXTERNAL_IP\n"); return 2; }
  const std::string logf = argv[1], ext = argv[2]; std::mutex mu;
  const int udp = ::socket(AF_INET, SOCK_DGRAM, 0); sockaddr_in a{}; a.sin_family = AF_INET; a.sin_addr.s_addr = htonl(INADDR_LOOPBACK); bind(udp, (sockaddr*)&a, sizeof a); socklen_t n = sizeof a; getsockname(udp, (sockaddr*)&a, &n); const int uport = ntohs(a.sin_port);
  const int tcp = ::socket(AF_INET, SOCK_STREAM, 0); int one = 1; setsockopt(tcp, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one); a.sin_port = 0; bind(tcp, (sockaddr*)&a, sizeof a); listen(tcp, 16); n = sizeof a; getsockname(tcp, (sockaddr*)&a, &n); const int tport = ntohs(a.sin_port);
  printf("ssdp=%d\n", uport); fflush(stdout);
  std::thread tu([&] { for (;;) { char b[1024]; sockaddr_in from{}; socklen_t fl = sizeof from; const long k = ::recvfrom(udp, b, sizeof b, 0, (sockaddr*)&from, &fl); if (k <= 0) continue;
    const std::string r = "HTTP/1.1 200 OK\r\nLOCATION: http://127.0.0.1:" + std::to_string(tport) + "/rootDesc.xml\r\nST: urn:schemas-upnp-org:device:InternetGatewayDevice:1\r\n\r\n"; ::sendto(udp, r.data(), r.size(), 0, (sockaddr*)&from, fl); } });
  for (;;) {
    const int c = ::accept(tcp, nullptr, nullptr); if (c < 0) continue;
    std::thread([&, c] { sock::set_timeout_ms(c, 1000); std::string req; char b[4096];
      for (;;) { const long k = ::recv(c, b, sizeof b, 0); if (k <= 0) break; req.append(b, (size_t)k); const size_t h = req.find("\r\n\r\n"); if (h != std::string::npos) { const std::string cl = upnp::header_value(req.substr(0, h + 2), "content-length"); if (req.size() >= h + 4 + (size_t)atoi(cl.c_str())) break; } }
      std::string body;
      if (req.rfind("GET /rootDesc.xml", 0) == 0) body = "<?xml version=\"1.0\"?><root><device><serviceList><service><serviceType>urn:schemas-upnp-org:service:WANIPConnection:1</serviceType><controlURL>/ctl/IPConn</controlURL></service></serviceList></device></root>";
      else { const std::string sa = upnp::header_value(req, "soapaction"); const std::string rb = req.substr(req.find("\r\n\r\n") == std::string::npos ? 0 : req.find("\r\n\r\n") + 4);
        { std::lock_guard<std::mutex> lk(mu); std::ofstream f(logf, std::ios::app); f << sa << " | " << rb << "\n"; }
        if (sa.find("GetExternalIPAddress") != std::string::npos) body = "<s:Envelope><s:Body><u:GetExternalIPAddressResponse><NewExternalIPAddress>" + ext + "</NewExternalIPAddress></u:GetExternalIPAddressResponse></s:Body></s:Envelope>";
        else if (sa.find("AddPortMapping") != std::string::npos) body = "<s:Envelope><s:Body><u:AddPortMappingResponse/></s:Body></s:Envelope>"; else body = "<s:Envelope><s:Body><u:DeletePortMappingResponse/></s:Body></s:Envelope>"; }
      const std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: text/xml\r\nContent-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body; ::send(c, resp.data(), resp.size(), 0); ::close(c); }).detach();
  }
}
