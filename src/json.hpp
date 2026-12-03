// Minimal JSON value/parser/serializer (enough for the HTTP API).
#pragma once
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace swarm {

struct Json {
  enum Type { Null, Bool, Num, Str, Arr, Obj } t = Null;
  bool b = false; double n = 0; std::string s;
  std::vector<Json> a; std::vector<std::pair<std::string, Json>> o;

  Json() = default;
  Json(bool v) : t(Bool), b(v) {}
  Json(int v) : t(Num), n(v) {}
  Json(long v) : t(Num), n((double)v) {}
  Json(unsigned long v) : t(Num), n((double)v) {}
  Json(long long v) : t(Num), n((double)v) {}                 // (on Windows size_t is unsigned long long, int64_t long long: not the types of Linux)
  Json(unsigned long long v) : t(Num), n((double)v) {}
  Json(unsigned v) : t(Num), n((double)v) {}
  Json(double v) : t(Num), n(v) {}
  Json(const char* v) : t(Str), s(v) {}
  Json(std::string v) : t(Str), s(std::move(v)) {}
  static Json array() { Json j; j.t = Arr; return j; }
  static Json object() { Json j; j.t = Obj; return j; }

  Json& set(const std::string& k, Json v) { t = Obj; o.emplace_back(k, std::move(v)); return *this; }
  Json& push(Json v) { t = Arr; a.push_back(std::move(v)); return *this; }
  const Json& get(const std::string& k) const {
    static const Json nul;
    for (auto& kv : o) if (kv.first == k) return kv.second;
    return nul;
  }
  bool is_null() const { return t == Null; }
  double num(double def = 0) const { return t == Num ? n : def; }
  std::string str(const std::string& def = "") const { return t == Str ? s : def; }

  static void esc(const std::string& in, std::string& out) {
    out += '"';
    for (unsigned char c : in) {
      switch (c) {
        case '"': out += "\\\""; break; case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break; case '\r': out += "\\r"; break; case '\t': out += "\\t"; break;
        default:
          if (c < 0x20) { char buf[8]; snprintf(buf, 8, "\\u%04x", c); out += buf; } else out += (char)c;
      }
    }
    out += '"';
  }
  void dump_to(std::string& out) const {
    switch (t) {
      case Null: out += "null"; break;
      case Bool: out += b ? "true" : "false"; break;
      case Num: { char buf[40]; if (n == (long long)n) snprintf(buf, 40, "%lld", (long long)n); else snprintf(buf, 40, "%.9g", n); out += buf; break; }
      case Str: esc(s, out); break;
      case Arr: out += '['; for (size_t i = 0; i < a.size(); i++) { if (i) out += ','; a[i].dump_to(out); } out += ']'; break;
      case Obj: out += '{'; for (size_t i = 0; i < o.size(); i++) { if (i) out += ','; esc(o[i].first, out); out += ':'; o[i].second.dump_to(out); } out += '}'; break;
    }
  }
  std::string dump() const { std::string r; dump_to(r); return r; }

  static Json parse(const std::string& src) { size_t i = 0; Json j = val(src, i); return j; }

 private:
  static void ws(const std::string& s, size_t& i) { while (i < s.size() && isspace((unsigned char)s[i])) i++; }
  static void fail(const char* m) { throw std::runtime_error(std::string("json: ") + m); }
  static void utf8(unsigned cp, std::string& o) {
    if (cp < 0x80) o += (char)cp;
    else if (cp < 0x800) { o += (char)(0xC0 | cp >> 6); o += (char)(0x80 | (cp & 63)); }
    else if (cp < 0x10000) { o += (char)(0xE0 | cp >> 12); o += (char)(0x80 | ((cp >> 6) & 63)); o += (char)(0x80 | (cp & 63)); }
    else { o += (char)(0xF0 | cp >> 18); o += (char)(0x80 | ((cp >> 12) & 63)); o += (char)(0x80 | ((cp >> 6) & 63)); o += (char)(0x80 | (cp & 63)); }
  }
  static std::string strv(const std::string& s, size_t& i) {
    std::string r; i++;  // opening quote
    while (i < s.size() && s[i] != '"') {
      if (s[i] == '\\') {
        i++; if (i >= s.size()) fail("bad escape");
        switch (s[i]) {
          case 'n': r += '\n'; break; case 't': r += '\t'; break; case 'r': r += '\r'; break;
          case 'b': r += '\b'; break; case 'f': r += '\f'; break;
          case 'u': {
            if (i + 4 >= s.size()) fail("bad \\u");
            unsigned cp = strtoul(s.substr(i + 1, 4).c_str(), nullptr, 16); i += 4;
            if (cp >= 0xD800 && cp < 0xDC00 && i + 6 < s.size() && s[i + 1] == '\\' && s[i + 2] == 'u') {
              unsigned lo = strtoul(s.substr(i + 3, 4).c_str(), nullptr, 16);
              cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00); i += 6;
            }
            utf8(cp, r); break;
          }
          default: r += s[i];
        }
        i++;
      } else r += s[i++];
    }
    if (i >= s.size()) fail("unterminated string");
    i++; return r;
  }
  static Json val(const std::string& s, size_t& i) {
    ws(s, i); if (i >= s.size()) fail("eof");
    char c = s[i];
    if (c == '{') {
      Json j = object(); i++; ws(s, i);
      if (s[i] == '}') { i++; return j; }
      for (;;) {
        ws(s, i); if (s[i] != '"') fail("key");
        std::string k = strv(s, i); ws(s, i);
        if (s[i++] != ':') fail("colon");
        j.o.emplace_back(k, val(s, i)); ws(s, i);
        if (s[i] == ',') { i++; continue; }
        if (s[i] == '}') { i++; return j; }
        fail("object");
      }
    }
    if (c == '[') {
      Json j = array(); i++; ws(s, i);
      if (s[i] == ']') { i++; return j; }
      for (;;) {
        j.a.push_back(val(s, i)); ws(s, i);
        if (s[i] == ',') { i++; continue; }
        if (s[i] == ']') { i++; return j; }
        fail("array");
      }
    }
    if (c == '"') return Json(strv(s, i));
    if (s.compare(i, 4, "true") == 0) { i += 4; return Json(true); }
    if (s.compare(i, 5, "false") == 0) { i += 5; return Json(false); }
    if (s.compare(i, 4, "null") == 0) { i += 4; return Json(); }
    char* end; double d = strtod(s.c_str() + i, &end);
    if (end == s.c_str() + i) fail("value");
    i = end - s.c_str(); return Json(d);
  }
};

}  // namespace swarm
