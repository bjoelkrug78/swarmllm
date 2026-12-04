// Llama-style blocks (arch 1): the portable sin/cos agrees with libm, rotation by RoPE keeps lengths and is undone by the inverse, a score q.k depends only on the DISTANCE of the positions, the
// config token round-trips ("256" stays byte for byte the old text for arch 0), and an arch 1 model has no position table.
#include <cmath>
#include <cstdio>
#include <sstream>
#include "model.hpp"
using namespace swarm;
static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); fails++; } } while (0)
int main() {
  double worst = 0; for (double a = -50; a < 3000; a += 0.37) { double s, c; sincos_portable(a, s, c); worst = std::max(worst, std::max(std::fabs(s - std::sin(a)), std::fabs(c - std::cos(a)))); }
  CHECK(worst < 1e-12, "sincos error %g", worst);
  const int H = 2, hd = 8, d = H * hd; const RopeTable& rt = rope_table(hd, 64);
  std::vector<float> q(3 * d), k(3 * d), q0, k0; for (int i = 0; i < 3 * d; i++) { q[i] = std::sin(1.3f * i + 0.2f); k[i] = std::cos(0.7f * i + 1.1f); }
  q0 = q; k0 = k; std::vector<float> r = q; rope_row(r.data(), H, H, hd, d, rt, 17, false);
  double n0 = 0, n1 = 0; for (int i = 0; i < 2 * d; i++) { n0 += q[i] * q[i]; n1 += r[i] * r[i]; } CHECK(std::fabs(n0 - n1) < 1e-4 * n0, "rotation changes the length: %g -> %g", n0, n1);
  for (int i = 2 * d; i < 3 * d; i++) CHECK(r[i] == q[i], "v was touched");
  rope_row(r.data(), H, H, hd, d, rt, 17, true); double back = 0; for (int i = 0; i < 3 * d; i++) back = std::max(back, (double)std::fabs(r[i] - q[i])); CHECK(back < 1e-5, "inverse does not undo: %g", back);
  // the score of q at position p and k at position u depends on p - u only
  auto score = [&](int p, int u) { std::vector<float> a = q0, b = k0; rope_row(a.data(), H, H, hd, d, rt, p, false); rope_row(b.data(), H, H, hd, d, rt, u, false); double s = 0; for (int i = 0; i < d; i++) s += (double)a[i] * b[d + i]; return s; };
  CHECK(std::fabs(score(5, 2) - score(25, 22)) < 1e-4 && std::fabs(score(5, 2) - score(40, 37)) < 1e-4 && std::fabs(score(5, 2) - score(5, 3)) > 1e-3, "scores are not relative: %g %g %g %g", score(5, 2), score(25, 22), score(40, 37), score(5, 3));
  Config c0; c0.ff = 192; Config c1; c1.ff = 192; c1.arch = 1; CHECK(ffs(c0) == "192" && ffs(c1) == "192+a1", "ffs: %s %s", ffs(c0).c_str(), ffs(c1).c_str());
  Config r1; std::istringstream is("192+a1 7"); int next = 0; is >> FfTok{r1} >> next; CHECK(r1.ff == 192 && r1.arch == 1 && next == 7, "FfTok read");
  Config r0; r0.arch = 1; std::istringstream is0("192 7"); is0 >> FfTok{r0} >> next; CHECK(r0.ff == 192 && r0.arch == 0 && next == 7, "FfTok read of an arch 0 token");
  { Config g; g.heads = 8; g.ff = 192; g.arch = 1; g.kvh = 2; CHECK(ffs(g) == "192+a1k2", "ffs gqa: %s", ffs(g).c_str()); Config rg; rg.heads = 8; std::istringstream is2("192+a1k2 9"); is2 >> FfTok{rg} >> next; CHECK(rg.ff == 192 && rg.arch == 1 && rg.kvh == 2 && next == 9, "FfTok gqa");
    g.kvh = 8; CHECK(ffs(g) == "192+a1", "kv heads = heads is plain multi-head attention: %s", ffs(g).c_str()); g.kvh = 2; g.d = 64; CHECK(g.kvd() == 16 && g.qkv_w() == 96 && g.kv_heads() == 2, "widths");
    size_t n8 = 0, n2 = 0; Config m8 = g; m8.kvh = 0; for (auto& s : model_specs(m8)) if (s.name == "l0.wqkv") n8 = spec_numel(s); for (auto& s : model_specs(g)) if (s.name == "l0.wqkv") n2 = spec_numel(s); CHECK(n2 < n8 && n2 == (size_t)64 * 96, "wqkv shrinks: %zu -> %zu", n8, n2); }
  bool pos0 = false, pos1 = false, w3 = false; for (auto& s : model_specs(c0)) if (s.name == "pos_emb") pos0 = true; for (auto& s : model_specs(c1)) { if (s.name == "pos_emb") pos1 = true; if (s.name == "l0.w3") w3 = true; }
  CHECK(pos0 && !pos1 && w3, "specs: pos_emb arch0 %d arch1 %d, w3 %d", pos0, pos1, w3);
  printf(fails ? "FAILED\n" : "llama blocks: ok\n"); return fails ? 1 : 0;
}
