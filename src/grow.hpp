// Function-preserving growth (docs/DESIGN.md, "Growing the model as resources arrive"): the grown model computes EXACTLY what the old one did.
//  * deeper: new residual blocks whose two output projections (wo, w2) are zero, so a block returns x + 0; its norm gains are 1, wqkv and w1 random.
//  * wider MLP: new neurons = extra COLUMNS of w1 [d, ff] (random) and extra ROWS of w2 [ff, d] (zero), appended at the end of the fma chain over ff,
//    so the sum over the old neurons is untouched and the new terms are exact zeros.
// Both are bit-exact under the numerics contract (every output element is one fixed-order fma chain). The same function grows Adam's moments
// (old values copied into the new layout, new entries zero), so a checkpoint can be grown too. The attention width is tied to d in this model
// (heads x head size = d), so more heads would mean a wider residual stream, which is not exact: not offered here.
#pragma once
#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include "model.hpp"

namespace swarm {

struct GrowSpec { int add_layers = 0; int at = -1; int new_ff = 0; };   // at: index of the first NEW layer in the grown model (-1: on top, just below the head)
using TensorMap = std::map<std::string, std::vector<float>>;           // tensors by name

inline Config grown_config(const Config& c, const GrowSpec& g) { Config n = c; n.layers += g.add_layers; if (g.new_ff > 0) n.ff = g.new_ff; return n; }

// The tensors of the grown model. weights = true: new parameters get their initial values; false (Adam moments): new entries are zero.
inline TensorMap grow_tensors(const Config& oc, const GrowSpec& g, const TensorMap& old, bool weights, uint64_t seed) {
  if (g.add_layers < 0 || (g.new_ff > 0 && g.new_ff < oc.ff)) throw std::runtime_error("a model can only grow");
  const int at = g.at < 0 ? oc.layers : g.at, add = g.add_layers;
  if (at > oc.layers) throw std::runtime_error("--at " + std::to_string(at) + " is beyond the last layer (" + std::to_string(oc.layers) + ")");
  const Config nc = grown_config(oc, g);
  TensorMap out;
  for (auto& s : model_specs(nc)) {
    const size_t n = spec_numel(s); std::vector<float> v(n, 0.f); const std::string& name = s.name;
    if (name[0] == 'l' && isdigit((unsigned char)name[1])) {
      const int li = atoi(name.c_str() + 1); const std::string part = name.substr(name.find('.') + 1);
      if (li >= at && li < at + add) {   // a new block: wo and w2 stay zero, so it adds nothing to the residual stream
        if (weights && part != "wo" && part != "w2") init_tensor(nc, name, v.data(), n, seed);
      } else {
        const int oi = li < at ? li : li - add; const std::vector<float>& ov = old.at(lname(oi, part.c_str()));
        if (nc.ff == oc.ff || (part != "w1" && part != "w2")) { if (ov.size() != n) throw std::runtime_error("tensor " + name + " has an unexpected size"); v = ov; }
        else if (part == "w1") {   // [d, ff]: extra columns
          if (weights) init_tensor(nc, name, v.data(), n, seed);
          for (int r = 0; r < oc.d; r++) std::copy(ov.begin() + (size_t)r * oc.ff, ov.begin() + (size_t)(r + 1) * oc.ff, v.begin() + (size_t)r * nc.ff);
        } else std::copy(ov.begin(), ov.end(), v.begin());   // w2 [ff, d]: extra rows at the end stay zero
      }
    } else v = old.at(name);
    out[name] = std::move(v);
  }
  return out;
}

}  // namespace swarm
