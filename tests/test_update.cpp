// The update module (src/update.hpp): version order, the signed manifest (what a tampered field, a wrong key, a changed package do), and an install into a folder: unpack, check, swap,
// the marker that lets a second node of the same machine skip the work, and what a broken package leaves behind (nothing).
#include <cstdio>
#include <fstream>
#include "../src/update.hpp"
using namespace swarm;
static int fails = 0, checks = 0;
#define CHECK(c) do { checks++; if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static void put(const std::string& p, const std::string& s, bool exec = false) { std::filesystem::create_directories(std::filesystem::path(p).parent_path()); std::ofstream(p, std::ios::binary) << s; if (exec) chmod(p.c_str(), 0755); }
static std::string slurp(const std::string& p) { std::ifstream f(p, std::ios::binary); return std::string((std::istreambuf_iterator<char>(f)), {}); }

int main() {
  // ---- versions
  CHECK(update::version_newer("v0.1.1", "v0.1.0")); CHECK(update::version_newer("0.2.0", "v0.1.9")); CHECK(update::version_newer("v0.1.10", "v0.1.9")); CHECK(update::version_newer("v1.0", "v0.9.9"));
  CHECK(!update::version_newer("v0.1.0", "v0.1.0")); CHECK(!update::version_newer("v0.1.0", "0.1.0")); CHECK(!update::version_newer("v0.0.9", "v0.1.0")); CHECK(!update::version_newer("dev", "v0.1.0")); CHECK(update::version_newer("v0.0.1", "dev"));
  CHECK(update::version_newer("v0.1.0.1", "v0.1.0")); CHECK(!update::version_newer("v0.1", "v0.1.0"));
  // ---- the manifest
  crypto::KeyPair owner = crypto::KeyPair::generate(), other = crypto::KeyPair::generate(); const std::string opk = crypto::hex(owner.pk, 32), xpk = crypto::hex(other.pk, 32);
  const std::string pkg = std::string("a package, as far as the manifest knows\n") + std::string(1000, '\x01');
  update::Manifest m = update::Manifest::make(owner, "v0.1.1", "linux-x86_64", "portable-1", pkg);
  CHECK(m.well_formed() && m.verify(opk) && !m.verify(xpk) && m.matches(pkg));
  update::Manifest back; CHECK(update::Manifest::parse_line(m.line(), back) && back.verify(opk) && back.line() == m.line());
  { update::Manifest t = m; t.version = "v0.1.2"; CHECK(!t.verify(opk)); }          // every field is signed
  { update::Manifest t = m; t.platform = "linux-arm64"; CHECK(!t.verify(opk)); }
  { update::Manifest t = m; t.numerics = "portable-2"; CHECK(!t.verify(opk)); }
  { update::Manifest t = m; t.size++; CHECK(!t.verify(opk)); }
  { update::Manifest t = m; t.sha512[0] = t.sha512[0] == 'a' ? 'b' : 'a'; CHECK(!t.verify(opk)); }
  { update::Manifest t = m; t.sig[3] = t.sig[3] == 'a' ? 'b' : 'a'; CHECK(!t.verify(opk)); }
  CHECK(!m.matches(pkg + "x")); { std::string p2 = pkg; p2[5] ^= 1; CHECK(!m.matches(p2)); }   // another package than the one that was signed
  CHECK(!update::Manifest::parse_line("update v0.1.1 linux-x86_64 portable-1 10 abc def", back));   // short hash and signature
  CHECK(!update::Manifest::parse_line("update v0.1.1;rm linux-x86_64 portable-1 " + std::to_string(m.size) + " " + m.sha512 + " " + m.sig, back));   // a word with a character that does not belong
  CHECK(!update::Manifest::parse_line("trainer v0.1.1 linux-x86_64 portable-1 " + std::to_string(m.size) + " " + m.sha512 + " " + m.sig, back));
  // ---- an install: a release folder is swapped for the one in the package
  namespace fs = std::filesystem; const std::string base = "/tmp/test_update_dir"; fs::remove_all(base); fs::create_directories(base);
  const std::string root = base + "/swarmllm-old", top = base + "/pkgsrc/swarmllm-v0.1.1-linux-x86_64";
  put(root + "/swarmllm", "#!/bin/sh\necho old\n", true); put(root + "/START-HERE.txt", "old\n"); put(root + "/marker.txt", "OLD\n");
  put(top + "/swarmllm", "#!/bin/sh\nif [ \"$1\" = version ]; then echo 'swarmllm v0.1.1'; echo 'arithmetic: portable-1 (test)'; fi\n", true); put(top + "/START-HERE.txt", "new\n"); put(top + "/marker.txt", "NEW\n");
  CHECK(update::run({"tar", "-czf", base + "/new.tar.gz", "-C", base + "/pkgsrc", "swarmllm-v0.1.1-linux-x86_64"}));
  const std::string tar = slurp(base + "/new.tar.gz"); update::Manifest mi = update::Manifest::make(owner, "v0.1.1", "linux-x86_64", "portable-1", tar); std::string err;
  CHECK(update::install(base + "/new.tar.gz", mi, root, err)); CHECK(slurp(root + "/marker.txt") == "NEW\n"); CHECK(slurp(root + "/.installed") == mi.sha512 + "\n"); CHECK(slurp(root + ".old/marker.txt") == "OLD\n");
  CHECK(fs::exists(root + "/swarmllm") && !fs::exists(root + ".new"));
  put(root + "/marker.txt", "TOUCHED\n"); CHECK(update::install(base + "/new.tar.gz", mi, root, err)); CHECK(slurp(root + "/marker.txt") == "TOUCHED\n");   // the second node of a machine: nothing is done again
  // a package that says another arithmetic than the manifest: refused, the installed folder untouched
  { put(top + "/extra.txt", "another package\n"); CHECK(update::run({"tar", "-czf", base + "/new2.tar.gz", "-C", base + "/pkgsrc", "swarmllm-v0.1.1-linux-x86_64"})); update::Manifest bad = update::Manifest::make(owner, "v0.1.1", "linux-x86_64", "portable-9", slurp(base + "/new2.tar.gz")); std::string e2; CHECK(!update::install(base + "/new2.tar.gz", bad, root, e2)); CHECK(!e2.empty()); CHECK(slurp(root + "/marker.txt") == "TOUCHED\n"); CHECK(!fs::exists(root + ".new")); }
  // a package that is not a release (no START-HERE.txt), and a file that is not an archive: refused
  { fs::remove_all(base + "/p2"); put(base + "/p2/x/swarmllm", "x\n", true); CHECK(update::run({"tar", "-czf", base + "/odd.tar.gz", "-C", base + "/p2", "x"})); update::Manifest o = update::Manifest::make(owner, "v0.1.3", "linux-x86_64", "portable-1", slurp(base + "/odd.tar.gz")); std::string e3; CHECK(!update::install(base + "/odd.tar.gz", o, root, e3)); }
  { put(base + "/junk.tar.gz", "this is not an archive"); update::Manifest o = update::Manifest::make(owner, "v0.1.4", "linux-x86_64", "portable-1", "junk"); std::string e4; CHECK(!update::install(base + "/junk.tar.gz", o, root, e4)); CHECK(slurp(root + "/marker.txt") == "TOUCHED\n"); }
  CHECK(update::install_root().empty());   // this test program is not in a release folder
  fs::remove_all(base);
  if (fails) { printf("%d of %d update checks FAILED\n", fails, checks); return 1; }
  printf("update: %d checks passed (version order, signed manifest, tampering, install and swap, refusals)\nall update tests passed\n", checks); return 0;
}
