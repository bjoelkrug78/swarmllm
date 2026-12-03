// Using the model from the command line: `synczero ask` and `synczero chat` talk to any node's API (every node serves it: a gateway that follows the swarm's leader).
#pragma once
#include <functional>
#include <string>
#include "net.hpp"

namespace swarm::client {

// POST a JSON body to "host:port"+path. For a streaming response (server-sent events) on_data is called with the payload of every "data:" line as it arrives
// (return false to stop). Returns the HTTP status (-1: cannot connect); for a status other than 200 the response body is put in *err_body.
inline int post_stream(const std::string& addr, const std::string& path, const std::string& body, const std::function<bool(const std::string&)>& on_data, std::string* err_body = nullptr, const std::string& extra_headers = "") {
  const auto c = addr.rfind(':'); if (c == std::string::npos) return -1;
  const int fd = net::dial(addr.substr(0, c), atoi(addr.c_str() + c + 1), 3000); if (fd < 0) return -1;
  net::Conn cn(fd); net::set_timeout(fd, 600000);
  if (!cn.write("POST " + path + " HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n" + extra_headers + "Content-Length: " + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body)) return -1;
  std::string l; if (!cn.line(l)) return -1;
  const auto sp = l.find(' '); const int code = sp == std::string::npos ? -1 : atoi(l.c_str() + sp + 1);
  while (cn.line(l) && !l.empty()) {}   // the headers
  if (code != 200) { if (err_body) { while (cn.fill()) {} *err_body = cn.buf; } return code; }
  while (cn.line(l)) if (l.rfind("data: ", 0) == 0 && !on_data(l.substr(6))) break;
  return 200;
}

}  // namespace swarm::client
