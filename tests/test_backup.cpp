// The archive format of a backup (src/backup.hpp) and the options of the swarm's own training (src/intent.hpp), without any swarm: a backup is cut into volumes when a volume is full,
// every volume describes itself, the last one lists the whole, and a check finds a damaged file, a missing volume, a volume of another backup and a drive that is already used.
#include <cstdio>
#include <random>
#include "../src/backup.hpp"
#include "../src/intent.hpp"
using namespace swarm;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static bool has(const std::vector<std::string>& v, const std::string& part) { for (auto& s : v) if (s.find(part) != std::string::npos) return true; return false; }

int main() {
  // ---- the options of a standing run ----
  std::string why;
  CHECK(intent::valid("", why)); CHECK(intent::valid("--batch 8 --lr 3e-3 --grow", why)); CHECK(intent::valid("--snapshot-every 50 --no-yield --microbatches 4 --dp 2", why));
  CHECK(!intent::valid("--steps 5", why) && why.find("not an option of a standing run") != std::string::npos);
  CHECK(!intent::valid("--data /etc/passwd", why)); CHECK(!intent::valid("--owner-key x", why)); CHECK(!intent::valid("--batch", why)); CHECK(!intent::valid("--batch eight", why)); CHECK(!intent::valid("--lr 3e-3; rm -rf /", why));
  CHECK(!intent::valid(std::string(400, ' ') + "--grow", why));   // (too long)
  CHECK(intent::normalize("  --batch    8  --grow ") == "--batch 8 --grow");

  // ---- a backup cut into volumes ----
  namespace fs = std::filesystem;
  const std::string root = "/tmp/synczero_test_backup_" + std::to_string(getpid()); fs::remove_all(root);
  std::vector<std::string> drives; for (int i = 0; i < 4; i++) { drives.push_back(root + "/drive" + std::to_string(i)); fs::create_directories(drives.back()); }
  std::mt19937 g(7); std::vector<std::string> blobs; for (int i = 0; i < 5; i++) { std::string b(300000, '\0'); for (auto& c : b) c = (char)g(); blobs.push_back(b); }
  backup::Header h; h.id = "0123456789abcdef"; h.swarm_id = "swarm-1"; h.config = "256 64 3 4 32 256"; h.replication = 2; h.created = 1700000000; h.corpus = true;
  std::string err;
  {
    backup::Writer w(h, "synczero-backup", drives, 700000, nullptr); w.set_model(41, 1165);
    for (int i = 0; i < 5; i++) CHECK(w.put(i < 3 ? "shard" : "data", i < 3 ? "l" + std::to_string(i) + ".bin" : "d00000" + std::to_string(i), blobs[i], err));
    CHECK(w.finish(err)); CHECK(w.volume_dirs().size() == 3);   // 300 KB each, 700 KB per volume: 2 + 2 + 1
    CHECK(w.files() == 5); CHECK(w.total_bytes() == 1500000);
  }
  std::vector<std::string> vd; for (int i = 0; i < 3; i++) vd.push_back(drives[i] + "/synczero-backup");
  { backup::Volume v; CHECK(backup::read_volume(vd[0], v, err)); CHECK(v.number == 1 && !v.last && v.items.size() == 2 && v.h.version == 41 && v.h.step == 1165 && v.h.config == "256 64 3 4 32 256" && v.h.corpus); }
  { backup::Volume v; CHECK(backup::read_volume(vd[2], v, err)); CHECK(v.number == 3 && v.last && v.volumes == 3 && v.manifest.size() == 5 && v.items.size() == 1); }
  { backup::Check c = backup::check(vd, true); CHECK(c.complete); CHECK(c.volumes == 3 && c.items == 5 && c.bytes == 1500000); CHECK(c.manifest.size() == 5 && c.manifest[3].kind == "data" && c.manifest[3].volume == 2);
    std::string b; CHECK(backup::read_file(c.files.at("shard/l1.bin"), b) && b == blobs[1]); CHECK(backup::read_file(c.files.at("data/d000004"), b) && b == blobs[4]); }
  { std::vector<std::string> shuffled = {vd[2], vd[0], vd[1]}; CHECK(backup::check(shuffled, true).complete); }   // the order of the drives does not matter
  { backup::Check c = backup::check({vd[0], vd[1]}, true); CHECK(!c.complete && has(c.problems, "last volume is not among them")); }
  { backup::Check c = backup::check({vd[0], vd[2]}, true); CHECK(!c.complete && has(c.problems, "volume 2 of 3 is missing")); }
  { backup::Check c = backup::check({vd[0], vd[0], vd[1], vd[2]}, true); CHECK(has(c.problems, "given twice")); }
  { std::string p = vd[1] + "/shards/l2.bin"; std::string b; CHECK(backup::read_file(p, b)); b[1000] ^= 0x55; std::ofstream(p, std::ios::binary).write(b.data(), (std::streamsize)b.size());
    backup::Check c = backup::check(vd, true); CHECK(!c.complete && has(c.problems, "l2.bin is damaged"));
    backup::Check q = backup::check(vd, false); CHECK(q.complete);   // (without --verify only sizes are looked at)
    b[1000] ^= 0x55; std::ofstream(p, std::ios::binary).write(b.data(), (std::streamsize)b.size()); CHECK(backup::check(vd, true).complete); }
  { fs::remove(vd[0] + "/shards/l0.bin"); backup::Check c = backup::check(vd, true); CHECK(!c.complete && has(c.problems, "l0.bin is missing")); }
  // a volume of another backup is not mixed in
  { const std::string other = root + "/other"; fs::create_directories(other); backup::Header h2 = h; h2.id = "ffffffffffffffff"; backup::Writer w2(h2, "synczero-backup", {other}, 0, nullptr); CHECK(w2.put("shard", "x.bin", blobs[0], err)); CHECK(w2.finish(err));
    backup::Check c = backup::check({vd[1], other + "/synczero-backup"}, false); CHECK(has(c.problems, "belongs to another backup")); }
  // a drive that already holds a backup is not overwritten; a file that does not fit; running out of drives
  { backup::Writer w3(h, "synczero-backup", {drives[0]}, 0, nullptr); CHECK(!w3.put("shard", "a.bin", blobs[0], err) && err.find("already holds a finished backup volume") != std::string::npos); }
  { const std::string e = root + "/e"; fs::create_directories(e); backup::Writer w4(h, "b", {e}, 100000, nullptr); CHECK(!w4.put("shard", "big.bin", blobs[0], err) && err.find("does not fit on one volume") != std::string::npos); }
  { const std::string e = root + "/f"; fs::create_directories(e); backup::Writer w5(h, "b", {e}, 400000, nullptr); CHECK(w5.put("shard", "a.bin", blobs[0], err)); CHECK(!w5.put("shard", "b.bin", blobs[1], err) && err.find("out of volumes") != std::string::npos); }
  { backup::Writer w6(h, "b", {root + "/not_there"}, 0, nullptr); CHECK(!w6.put("shard", "a.bin", blobs[0], err) && err.find("is not a directory") != std::string::npos); }
  { const std::string e = root + "/g"; fs::create_directories(e); int asked = 0; backup::Writer w7(h, "b", {e}, 400000, [&](int n) -> std::string { asked++; const std::string d = root + "/g" + std::to_string(n); fs::create_directories(d); return d; });
    CHECK(w7.put("shard", "a.bin", blobs[0], err)); CHECK(w7.put("shard", "b.bin", blobs[1], err)); CHECK(w7.finish(err)); CHECK(asked == 1 && w7.volume_dirs().size() == 2); }   // the next drive is asked for when the first is full
  fs::remove_all(root);
  if (fails) { printf("%d backup checks FAILED\n", fails); return 1; }
  puts("all backup tests passed"); return 0;
}
