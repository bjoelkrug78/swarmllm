// What the swarm looks like from outside: GET /metrics on the leader's API port (the same address as /status and /ui) in the Prometheus text format, so that Prometheus, Grafana Agent, VictoriaMetrics or a
// plain `curl` can watch a seed from another machine. Everything is made from the leader's /status; nothing here changes what the swarm does. Counters (..._total) start with the swarm and survive a change of leader.
#pragma once
#include <cstdio>
#include <string>
#include "json.hpp"

namespace swarm {
namespace metrics {

inline std::string label_escape(const std::string& v) { std::string o; for (char c : v) { if (c == '\\' || c == '"') o += '\\'; if (c == '\n') o += "\\n"; else o += c; } return o; }

inline std::string prometheus(const Json& s) {
  std::string o; char b[96];
  auto num = [&](double v) { snprintf(b, sizeof b, "%.10g", v); return std::string(b); };
  auto put = [&](const char* name, const char* type, const char* help, double v) { o += std::string("# HELP ") + name + " " + help + "\n# TYPE " + name + " " + type + "\n" + name + " " + num(v) + "\n"; };
  const Json& n = s.get("network"); const Json& d = s.get("data"); const Json& t = s.get("training"); const Json& tt = s.get("totals"); const Json& au = s.get("audit"); const Json& sv = s.get("serving"); const Json& m = s.get("master"); const Json& md = s.get("model");
  const std::string h = s.get("health").s; put("synczero_health", "gauge", "0 green (every piece is fully replicated), 1 yellow, 2 red", h == "green" ? 0 : h == "yellow" ? 1 : 2);
  put("synczero_nodes_alive", "gauge", "nodes that answered the leader in the last few seconds", n.get("nodes_alive").num(0));
  put("synczero_nodes", "gauge", "nodes the swarm knows", n.get("nodes_total").num(0));
  put("synczero_machines", "gauge", "distinct machines among the nodes", n.get("machines").num(0));
  put("synczero_threads", "gauge", "compute threads the nodes were given", n.get("threads_configured").num(0));
  put("synczero_disk_quota_bytes", "gauge", "disk the nodes were given, in all", n.get("disk_quota_bytes").num(0));
  put("synczero_disk_used_bytes", "gauge", "disk the swarm uses, in all", n.get("disk_used_bytes").num(0));
  put("synczero_ram_quota_bytes", "gauge", "memory the nodes were given, in all", n.get("ram_quota_bytes").num(0));
  put("synczero_ram_in_use_bytes", "gauge", "memory the nodes use for weights and conversations", n.get("ram_in_use_bytes").num(0));
  put("synczero_model_bytes", "gauge", "size of one copy of the model", n.get("model_bytes").num(0));
  put("synczero_model_fill_ratio", "gauge", "share of the swarm's disk quota that the model's copies take", n.get("model_fill").num(0));
  put("synczero_model_parameters", "gauge", "parameters of the model", md.get("params").num(0));
  put("synczero_model_layers", "gauge", "blocks of the model", md.get("layers").num(0));
  put("synczero_corpus_bytes", "gauge", "text in the swarm (one copy)", d.get("bytes").num(0));
  put("synczero_corpus_chunks", "gauge", "pieces the text is stored in", d.get("shards").num(0));
  put("synczero_corpus_stored_bytes", "gauge", "bytes the corpus takes on the nodes, all copies and parity", d.get("stored_bytes").num(0));
  put("synczero_corpus_min_copies", "gauge", "the fewest live copies any piece of the text has", d.get("copies_min").num(0));
  put("synczero_corpus_under_replicated_chunks", "gauge", "pieces being copied to reach their replication", d.get("under_replicated").num(0));
  put("synczero_corpus_lost_chunks", "gauge", "pieces with no live copy", d.get("lost").num(0));
  put("synczero_training_active", "gauge", "1 while a training run is going", t.get("active").b ? 1 : 0);
  put("synczero_training_step", "gauge", "step of the training run", t.get("step").num(0));
  put("synczero_training_loss", "gauge", "loss of the last training steps", t.get("loss").num(0));
  put("synczero_trained_tokens_total", "counter", "tokens the model has been trained on", tt.get("trained_tokens").num(0));
  put("synczero_served_prompt_tokens_total", "counter", "prompt tokens of the requests answered", tt.get("served_prompt_tokens").num(0));
  put("synczero_served_new_tokens_total", "counter", "tokens generated for requests", tt.get("served_new_tokens").num(0));
  put("synczero_requests_total", "counter", "requests answered", tt.get("requests").num(0));
  put("synczero_serve_tokens_per_second", "gauge", "tokens generated per second over the last minute", tt.get("serve_tok_s_60s").num(0));
  put("synczero_serving_version", "gauge", "the version of the model that answers", sv.get("version").num(0));
  put("synczero_serving_int8", "gauge", "1 while answers come from the int8 copies", sv.get("precision").s == "int8" ? 1 : 0);
  put("synczero_audit_runs_total", "counter", "audits of nodes' work", au.get("runs").num(0));
  put("synczero_audit_mismatches_total", "counter", "audits in which a node's result differed", au.get("mismatches").num(0));
  put("synczero_audit_distrusted_nodes", "gauge", "nodes the audits distrust", (double)au.get("distrusted").a.size());
  put("synczero_leader_uptime_seconds", "gauge", "how long this leader has led", m.get("uptime_s").num(0));
  put("synczero_leader_rss_bytes", "gauge", "memory the leader process uses", m.get("rss_bytes").num(0));
  o += "# HELP synczero_node_up 1 if the node answers, 0 if not\n# TYPE synczero_node_up gauge\n";
  for (auto& nd : s.get("nodes").a) o += "synczero_node_up{node=\"" + label_escape(nd.get("label").s.empty() ? nd.get("name").s : nd.get("label").s) + "\"} " + (nd.get("state").s == "alive" ? "1" : "0") + "\n";
  o += "# HELP synczero_node_availability share of the time the node was reachable (smoothed)\n# TYPE synczero_node_availability gauge\n";
  for (auto& nd : s.get("nodes").a) o += "synczero_node_availability{node=\"" + label_escape(nd.get("label").s.empty() ? nd.get("name").s : nd.get("label").s) + "\"} " + num(nd.get("availability").num(0)) + "\n";
  return o;
}

}  // namespace metrics
}  // namespace swarm
