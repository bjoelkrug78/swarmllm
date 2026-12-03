// The corpus in the swarm (src/data.hpp): cutting a window out of a corpus that lives in chunks, whatever the chunk sizes, gives exactly the bytes of the corpus; the window
// descriptions survive the trip to a worker; the sampler picks the same windows whether the corpus is in memory or in chunks; names and hashes are what the workers rely on.
#include <cstdio>
#include <random>
#include "../src/data.hpp"
#include "../src/train.hpp"
using namespace swarm;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

int main() {
  {   // a directory's hidden files (.source.json: the provenance of the text, .DS_Store, ...) are not part of the corpus; the others are, in name order
    namespace fs = std::filesystem; const std::string d = "/tmp/swarmllm_test_data_hidden_" + std::to_string(getpid()); fs::remove_all(d); fs::create_directories(d);
    for (auto n : {"b.txt", "a.txt", ".source.json", ".hidden"}) std::ofstream(d + "/" + n) << n;
    auto v = corpus_files(d); CHECK(v.size() == 2 && v[0] == d + "/a.txt" && v[1] == d + "/b.txt"); CHECK(load_corpus(d) == "a.txt\nb.txt");
    CHECK(corpus_files(d + "/.source.json").size() == 1);   // (a file named on its own is taken as it is)
    fs::remove_all(d);
  }
  std::mt19937_64 rng(7); size_t crossing = 0, windows = 0;
  for (int round = 0; round < 60; round++) {
    const size_t total = 2000 + rng() % 3000; std::string corpus(total, 0); for (auto& c : corpus) c = (char)(rng() & 0xff);
    std::vector<data::Shard> v; std::vector<std::string> bytes; size_t off = 0; long id = 0;
    while (off < total) { size_t n = std::min<size_t>(1 + rng() % (round % 3 == 0 ? 4 : 300), total - off); v.push_back({data::shard_name(id++), n, data::content_hash(corpus.substr(off, n))}); bytes.push_back(corpus.substr(off, n)); off += n; }   // chunks of 1..4 bytes in every third round: a window spans many
    data::Layout L; L.set(v); CHECK(L.total == total);
    auto read = [&](const std::vector<data::Segment>& segs) { std::string got; for (auto& s : segs) { const size_t idx = std::stoul(s.shard.substr(1)); CHECK(s.off + s.len <= bytes[idx].size()); got += bytes[idx].substr(s.off, s.len); } return got; };
    for (int k = 0; k < 200; k++) {
      const size_t len = 1 + rng() % 200, start = rng() % (total - len + 1); auto segs = L.cut(start, len);
      CHECK(read(segs) == corpus.substr(start, len)); windows++; if (segs.size() > 1) crossing++;
      for (auto& s : segs) s.holders = {"10.0.0.1:7000", "10.0.0.2:7001"};
      std::vector<data::Segment> back; CHECK(data::decode_window(data::encode_window(segs), back)); CHECK(back.size() == segs.size());
      for (size_t i = 0; i < back.size() && i < segs.size(); i++) CHECK(back[i].shard == segs[i].shard && back[i].off == segs[i].off && back[i].len == segs[i].len && back[i].holders == segs[i].holders);
    }
    CHECK(L.cut(total - 5, 10).empty()); CHECK(L.cut(0, 0).empty()); CHECK(L.cut(total, 1).empty());   // outside the corpus, or nothing
    const size_t ntr = total - total / 20; const int T = 16, B = 6; const auto batch = sample_batch(corpus, ntr, T, B, 3, 11);
    const auto starts = sample_starts(ntr, T, B, 3, 11);   // the same windows, drawn from the chunks
    for (int b = 0; b < B; b++) { const std::string w = read(L.cut(starts[b], T + 1)); CHECK(w.size() == (size_t)T + 1); for (int t = 0; t <= T; t++) CHECK((unsigned char)w[t] == batch[b][t]); }
  }
  printf("%zu of %zu random windows crossed a chunk boundary\n", crossing, windows); CHECK(crossing > 1000);
  CHECK(data::valid_name("d000001")); CHECK(data::valid_name("d1234567")); CHECK(!data::valid_name("../etc/pw")); CHECK(!data::valid_name("d00000x")); CHECK(!data::valid_name("d1")); CHECK(!data::valid_name("x000001")); CHECK(!data::valid_name(std::string(30, 'd')));
  CHECK(data::content_hash("abc").size() == 32); CHECK(data::content_hash("abc") != data::content_hash("abd"));
  std::vector<data::Segment> bad; CHECK(!data::decode_window("d000001/5/0/", bad)); CHECK(!data::decode_window("../x/5/6/h:1", bad)); CHECK(!data::decode_window("d000001/5", bad)); CHECK(!data::decode_window("", bad));
  puts(fails ? "FAIL" : "all data tests passed"); return fails ? 1 : 0;
}
