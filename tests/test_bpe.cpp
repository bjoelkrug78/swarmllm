// The BPE tokenizer (src/bpe.hpp): text cut into pieces that cover it exactly; training that is deterministic; encode and decode that lose nothing, for any bytes; the file format.
#include <cstdio>
#include <random>
#include "../src/bpe.hpp"
using namespace swarm;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static std::vector<std::string> pieces(const std::string& t) { std::vector<std::string> v; bpe::for_pieces(t, [&](std::string_view p) { v.push_back(std::string(p)); }); return v; }
using V = std::vector<std::string>;

int main() {
  // ---- pieces: the rule, on examples
  CHECK(pieces("Hello world!") == (V{"Hello", " world", "!"}));
  CHECK(pieces("a  b") == (V{"a", " ", " b"}));                       // the last space of a run goes with the word
  CHECK(pieces("x\n\ny") == (V{"x", "\n\n", "y"}));
  CHECK(pieces("n = 42;") == (V{"n", " =", " 42", ";"}));
  CHECK(pieces("don't") == (V{"don", "'", "t"}));
  CHECK(pieces("  ") == (V{"  "}) && pieces(" ") == (V{" "}) && pieces("").empty());
  CHECK(pieces("caf\xc3\xa9 ok") == (V{"caf\xc3\xa9", " ok"}));       // UTF-8 bytes are letters: the word stays whole
  CHECK(pieces("a\n b") == (V{"a", "\n", " b"}));
  std::mt19937_64 g(5);
  for (int r = 0; r < 300; r++) {                                      // the pieces always cover the text exactly, never empty, for any bytes
    std::string t(g() % 200, 0); for (auto& c : t) c = (char)(r % 3 == 0 ? g() : " \n\tab1,.!_\xc3"[g() % 12]);
    std::string back; bool empty = false; bpe::for_pieces(t, [&](std::string_view p) { if (p.empty()) empty = true; back += p; }); CHECK(back == t && !empty);
  }
  // ---- training: deterministic, and it compresses
  std::string text; for (int i = 0; i < 400; i++) text += "the cat sat on the mat. One day, a little girl named Lily found 12 needles in room " + std::to_string(i % 7) + ".\n<|endoftext|>\n";
  bpe::Tokenizer a = bpe::train(text, 400), b = bpe::train(text, 400);
  CHECK(a.serialize() == b.serialize() && a.hash() == b.hash());
  CHECK(a.vocab() == 257 + (int)a.merges.size() && a.merges.size() > 50 && a.merges.size() <= 143);
  CHECK(a.end_of_text() == 256 + (int)a.merges.size());
  auto ids = a.encode(text); CHECK(ids.size() * 3 < text.size());     // repeated text: more than 3 bytes per token (143 merges only)
  CHECK(a.decode(ids) == text);
  size_t eots = 0; for (int id : ids) if (id == a.end_of_text()) eots++; CHECK(eots == 400);   // every separator became the special token
  // ---- encode / decode lose nothing, for any bytes
  for (int r = 0; r < 200; r++) {
    std::string t(g() % 300, 0); for (auto& c : t) c = (char)(r % 2 ? g() : "the cat sat on a mat \n.,<|endoftext|>"[g() % 36]);
    CHECK(a.decode(a.encode(t)) == t); CHECK(a.decode(a.encode(t, false)) == t);
  }
  CHECK(a.decode(a.encode("<|endoftext|>")) == "<|endoftext|>" && a.encode("<|endoftext|>").size() == 1 && a.encode("<|endoftext|>", false).size() > 1);
  CHECK(a.encode("").empty()); CHECK(a.decode({}).empty());
  // the merge order is the rank: encoding applies the earliest-learned pair first (hand-checkable on one word)
  { bpe::Tokenizer t = bpe::train("aaaa aaaa aaaa aaaa", 262); CHECK(t.merges.size() >= 2 && t.merges[0] == std::make_pair((int)'a', (int)'a')); CHECK(t.decode(t.encode("aaaa")) == "aaaa"); CHECK(t.encode("aaaa").size() <= 2); }
  // ---- the file
  bpe::Tokenizer c; CHECK(bpe::Tokenizer::parse(a.serialize(), c)); CHECK(c.serialize() == a.serialize() && c.hash() == a.hash() && c.encode(text) == ids);
  CHECK(!bpe::Tokenizer::parse("nonsense", c)); CHECK(!bpe::Tokenizer::parse("synczero-bpe 1\n2\n0 1\n300 0\n", c));   // a merge may only use tokens that exist
  // ---- training windows: from a span of bytes, exactly the tokens of the whole corpus from where the window begins
  {
    std::mt19937_64 gw(11); std::vector<std::string> words; for (int i = 0; i < 400; i++) { std::string w; for (int k = 1 + gw() % 7; k > 0; k--) w += (char)('a' + gw() % 26); words.push_back(w); }
    std::string corpus;
    for (int doc = 0; doc < 300; doc++) {
      for (int k = 20 + gw() % 80; k > 0; k--) {
        const int kind = (int)(gw() % 20); corpus += kind < 12 ? words[gw() % words.size()] : kind < 14 ? std::to_string(gw() % 100000) : kind < 16 ? std::string(1, ".,;:!?\"'()-"[gw() % 11]) : kind < 17 ? "\n" : kind < 18 ? "  " : kind < 19 ? "caf\xc3\xa9" : "<|";
        corpus += (gw() % 9 == 0) ? "" : " ";
      }
      corpus += "\n<|endoftext|>\n";
    }
    bpe::Tokenizer tk = bpe::train(corpus, 700); const std::vector<int> gt = tk.encode(corpus); CHECK(tk.decode(gt) == corpus);
    std::vector<size_t> off(gt.size() + 1, 0); for (size_t k = 0; k < gt.size(); k++) off[k + 1] = off[k] + tk.bytes_of[gt[k]].size();
    std::unordered_map<size_t, size_t> at; for (size_t k = 0; k < gt.size(); k++) at[off[k]] = k;   // byte offset -> index of the token that begins there
    for (int T : {8, 16, 33}) {
      const size_t S = (size_t)bpe::span_bytes(T); int checked = 0, from_start = 0;
      for (int r = 0; r < 4000; r++) {
        const size_t start = r == 0 ? 0 : 1 + gw() % (corpus.size() - S - 2); std::vector<int> w;
        const size_t cov = bpe::window_tokens(tk, std::string_view(corpus).substr(start ? start - 1 : 0, S), start > 0, (size_t)T + 1, w); CHECK(w.size() == (size_t)T + 1);
        size_t i = start; if (start > 0) { i = start; while (!bpe::sure_boundary((unsigned char)corpus[i - 1], (unsigned char)corpus[i])) i++; }
        if (start > 0 && i - start >= 64) continue;                      // (no boundary within 64 bytes: the rule falls back, not tested here)
        auto it = at.find(i); CHECK(it != at.end());                       // a piece boundary: a token begins there in the whole corpus
        if (it == at.end()) break;
        bool same = true; size_t exp_bytes = 0; for (int k = 0; k <= T; k++) { if (w[k] != gt[it->second + k]) same = false; exp_bytes += tk.bytes_of[gt[it->second + k]].size(); }
        CHECK(same); CHECK(cov == exp_bytes); checked++; if (start == 0) from_start++;
      }
      CHECK(checked > 3500 && from_start == 1);
    }
    // a corpus too short for the span: the window is padded with end-of-text tokens, and it is still the same function of the same bytes
    std::vector<int> w; bpe::window_tokens(tk, "ab", false, 8, w); CHECK(w.size() == 8 && w.back() == tk.end_of_text());
    std::vector<int> w2; bpe::window_tokens(tk, "", false, 5, w2); CHECK(w2.size() == 5 && w2[0] == tk.end_of_text());
  }
  // ---- limits: no merges possible, tiny vocab
  bpe::Tokenizer z = bpe::train("abc", 257); CHECK(z.merges.empty() && z.vocab() == 257 && z.decode(z.encode("hello")) == "hello");
  bpe::Tokenizer y = bpe::train("", 1000); CHECK(y.merges.empty());
  if (fails) { printf("%d bpe checks FAILED\n", fails); return 1; }
  printf("bpe: %zu merges learned from %zu bytes -> %.2f bytes per token; encode/decode lose nothing; deterministic\n", a.merges.size(), text.size(), (double)text.size() / ids.size());
  puts("all bpe tests passed"); return 0;
}
