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
  CHECK(!bpe::Tokenizer::parse("nonsense", c)); CHECK(!bpe::Tokenizer::parse("swarmllm-bpe 1\n2\n0 1\n300 0\n", c));   // a merge may only use tokens that exist
  // ---- limits: no merges possible, tiny vocab
  bpe::Tokenizer z = bpe::train("abc", 257); CHECK(z.merges.empty() && z.vocab() == 257 && z.decode(z.encode("hello")) == "hello");
  bpe::Tokenizer y = bpe::train("", 1000); CHECK(y.merges.empty());
  if (fails) { printf("%d bpe checks FAILED\n", fails); return 1; }
  printf("bpe: %zu merges learned from %zu bytes -> %.2f bytes per token; encode/decode lose nothing; deterministic\n", a.merges.size(), text.size(), (double)text.size() / ids.size());
  puts("all bpe tests passed"); return 0;
}
