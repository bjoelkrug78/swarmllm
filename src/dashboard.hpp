// Browser dashboard, served by the master at /ui (and /). One self-contained page (no external files):
// it polls /status every second and draws the cluster, disk/RAM per node, route, throughput, requests.
#pragma once
#include <string>

namespace swarm {

// The page embeds the current status (first paint needs no round trip); it then polls /status every second.
inline std::string dashboard_html(const std::string& status_json = "null") {
  std::string page = R"HTML(<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>swarmllm</title>
<style>
:root{--bg:#fff;--fg:#1d2433;--mut:#667085;--card:#f6f8fb;--line:#e3e8ef;--ok:#16a34a;--warn:#d97706;--bad:#dc2626;--acc:#2563eb;--bar:#dbe3ee;--kv:#d97706}
@media (prefers-color-scheme:dark){:root{--bg:#0f141b;--fg:#e6edf3;--mut:#8b98a9;--card:#161d27;--line:#263140;--bar:#263140;--acc:#5b9dff}}
pre:empty{display:none}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1180px;margin:0 auto;padding:16px}
h1{font-size:18px;margin:0}h2{font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--mut);margin:20px 0 8px;font-weight:600}
.top{display:flex;gap:12px;align-items:center;flex-wrap:wrap}.badge{padding:2px 10px;border-radius:99px;color:#fff;font-weight:600;font-size:12px;background:var(--mut)}
.badge.green{background:var(--ok)}.badge.yellow{background:var(--warn)}.badge.red,.badge.bad{background:var(--bad)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}.card b{display:block;font-size:20px}.card span{color:var(--mut);font-size:12px}
table{border-collapse:collapse;width:100%}th,td{padding:6px 8px;text-align:left;border-bottom:1px solid var(--line);vertical-align:middle;white-space:nowrap}th{color:var(--mut);font-weight:600;font-size:12px}
.wrap{overflow-x:auto;border:1px solid var(--line);border-radius:10px}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;background:var(--bad);margin-right:6px}.dot.on{background:var(--ok)}
.bar{display:flex;height:8px;width:130px;background:var(--bar);border-radius:4px;overflow:hidden}.bar span{display:block;height:100%}.b1{background:var(--acc)}.b2{background:var(--kv)}
.small{color:var(--mut);font-size:12px}.route{display:flex;flex-wrap:wrap;gap:6px;align-items:center}.hop{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:3px 8px}
textarea,input{font:inherit;color:inherit;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:6px 8px}textarea{width:100%;min-height:54px}
button{font:inherit;background:var(--acc);color:#fff;border:0;border-radius:8px;padding:6px 14px;cursor:pointer}pre{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px;white-space:pre-wrap;word-break:break-all;margin:8px 0 0}
</style></head><body><main>
<div class="top"><h1 id="title">swarmllm</h1><span id="health" class="badge">connecting</span><span id="sub" class="small"></span></div><pre id="err" class="small" style="color:var(--bad)"></pre>
<h2>Network</h2><div class="grid" id="cards"></div>
<h2>Throughput</h2><div class="card"><div style="display:flex;gap:18px;align-items:center;flex-wrap:wrap"><div><b id="tps">0</b><span>tokens/s now</span></div><svg id="spark" width="360" height="46" viewBox="0 0 360 46"></svg><div class="small" id="perf"></div></div></div>
<h2>Training</h2><div class="card" id="trcard"><div style="display:flex;gap:18px;align-items:center;flex-wrap:wrap"><div><b id="trstep">-</b><span id="trsub">no training run yet</span></div><svg id="trspark" width="360" height="46" viewBox="0 0 360 46"></svg><div class="small" id="trinfo"></div></div></div>
<h2>Nodes</h2><div class="wrap"><table><thead><tr><th>node</th><th>address</th><th>where</th><th>release</th><th>disk used / quota</th><th>RAM: weights + KV / quota</th><th>RAM hit</th><th>sessions</th><th>cpu</th><th>fs free</th><th>shards</th></tr></thead><tbody id="nodes"></tbody></table></div>
<h2>Token budgets</h2><div class="small" id="bsub"></div><div class="wrap"><table><thead><tr><th>node</th><th>entitlement (tokens/s)</th><th>bucket</th><th>used</th><th>served / refused</th></tr></thead><tbody id="budget"></tbody></table></div>
<h2>Pipeline route (one generation step)</h2><div class="route" id="route"></div>
<h2>Requests</h2><div class="wrap"><table><thead><tr><th>request</th><th>state</th><th>prompt tok</th><th>new tok</th><th>seconds</th><th>tok/s</th></tr></thead><tbody id="reqs"></tbody></table></div>
<h2>Shards</h2><div class="wrap"><table><thead><tr><th>shard</th><th>version</th><th>health</th><th>copies (* = fresh, alive)</th></tr></thead><tbody id="shards"></tbody></table></div>
<h2>Try it</h2><div class="card"><textarea id="prompt">Hello, swarm</textarea>
<div style="margin-top:8px;display:flex;gap:10px;align-items:center;flex-wrap:wrap"><label class="small">max tokens <input id="mt" size="4" value="100"></label><label class="small">temperature <input id="temp" size="3" value="0"></label><button id="go">Generate</button></div><pre id="out"></pre></div>
</main><script>window.__S=/*S*/null;</script><script>
var $=function(id){return document.getElementById(id)};
function hs(b){var u=['B','KB','MB','GB','TB'],i=0;b=+b||0;while(b>=1000&&i<4){b/=1000;i++}return (i?b.toFixed(1):b.toFixed(0))+' '+u[i]}
function dur(s){s=+s||0;if(s<90)return s.toFixed(0)+'s';if(s<5400)return Math.floor(s/60)+'m'+('0'+Math.floor(s%60)).slice(-2)+'s';return (s/3600).toFixed(1)+'h'}
function el(t,c,x){var e=document.createElement(t);if(c)e.className=c;if(x!=null)e.textContent=x;return e}
function td(r,x,c){var e=el('td',c,x);r.appendChild(e);return e}
function bar(parts,total){var b=el('div','bar');parts.forEach(function(p){var s=el('span',p.c);s.style.width=(total?Math.min(100,100*p.v/total):0)+'%';b.appendChild(s)});return b}
function card(l,v,sub){var c=el('div','card');c.appendChild(el('b',null,v));c.appendChild(el('span',null,l+(sub?' · '+sub:'')));return c}
var hist=[],prev=null;
function safe(f){try{f();$('err').textContent=''}catch(e){$('err').textContent='dashboard error: '+e+(e.stack?' @ '+String(e.stack).split('\n')[0]:'')}}
function render(s){
  var m=s.master||{},n=s.network||{},p=s.perf||{};
  $('title').textContent='swarmllm'+(m.name?' · '+m.name:'');
  var h=$('health');h.textContent=(s.maintenance?'MAINTENANCE':(s.health||'?'));h.className='badge '+(s.maintenance?'yellow':(s.health||''));
  $('sub').textContent='replication R='+s.replication+' · master '+(m.address||'?')+' · up '+dur(m.uptime_s)+' · rss '+hs(m.rss_bytes);
  var c=$('cards');c.textContent='';
  var lf=s.life||{};if(lf.state)c.appendChild(card('the model',lf.state==='awake'?'awake':'waking',(lf.train_intent?'trains by itself: '+(lf.training==='auto'?'running':lf.training==='waiting'?'waiting':lf.training):'training: '+lf.training)+(lf.note?' · '+lf.note:'')));
  c.appendChild(card('nodes alive',n.nodes_alive+' / '+n.nodes_total,n.machines+' machine(s)'));
  c.appendChild(card('compute threads',String(n.threads_configured),'of '+n.hw_threads_total+' hardware'));
  c.appendChild(card('disk quota',hs(n.disk_quota_bytes),'used '+hs(n.disk_used_bytes)));
  c.appendChild(card('RAM quota',hs(n.ram_quota_bytes),'in use '+hs(n.ram_in_use_bytes)));
  c.appendChild(card('machine disks free',hs(n.machine_fs_free_bytes),'of '+hs(n.machine_fs_total_bytes)));
  c.appendChild(card('model',hs(n.model_bytes),'x'+s.replication+' = '+hs(n.model_stored_bytes)+' stored'));
  var sv=s.serving||{};if(sv.mode)c.appendChild(card('serving version',sv.version>=0?String(sv.version):'-',sv.mode==='training'?'a published snapshot, training goes on':sv.mode==='maintenance'?'out of service':'the live model'));
  c.appendChild(card('usable capacity',hs(n.usable_model_bytes),((n.model_fill||0)*100).toFixed(2)+'% full'));
  var dd=s.data||{};if(dd.shards>0)c.appendChild(card('corpus in the swarm',hs(dd.bytes),dd.shards+' chunks, '+dd.copies_min+'+ copies each'+(dd.under_replicated?' ('+dd.under_replicated+' being copied)':'')+(dd.lost?' - '+dd.lost+' LOST':'')));
  var steps=(p.prefill_steps||0)+(p.decode_steps||0),now=Date.now();
  if(prev){var dt=(now-prev.t)/1000;if(dt>0){hist.push(Math.max(0,(steps-prev.s)/dt));if(hist.length>60)hist.shift()}}
  prev={t:now,s:steps};if(p.tok_s_history&&p.tok_s_history.length)hist=p.tok_s_history.slice(-60);var cur=hist.length?hist[hist.length-1]:0;$('tps').textContent=cur.toFixed(1);
  var mx=Math.max.apply(null,hist.concat([1])),pts=hist.map(function(v,i){return (i*6)+','+(44-42*v/mx)}).join(' ');
  $('spark').innerHTML='<polyline fill="none" stroke="#2563eb" stroke-width="2" points="'+pts+'"/>';
  $('perf').textContent=(p.batching?'batching on · avg batch '+(p.avg_batch||0).toFixed(1):'batching off')+' · hop '+(p.avg_hop_ms||0).toFixed(2)+' ms (worker '+(p.avg_worker_compute_ms||0).toFixed(2)+' ms) · recoveries '+(p.recoveries||0);
  var tr=s.training||{};if(tr.step>0){$('trstep').textContent='step '+tr.step+(tr.steps>0?' / '+tr.steps:' (no end)');$('trsub').textContent=(tr.active?'training now':'last run')+' - loss '+(+tr.loss).toFixed(3);
    var hh=tr.history||[],lo=Math.min.apply(null,hh.concat([99])),hi=Math.max.apply(null,hh.concat([0])),n=Math.max(1,hh.length-1),
      X=function(i){return (i*358/n).toFixed(1)},Y=function(v){return (44-42*(v-lo)/Math.max(1e-9,hi-lo)).toFixed(1)},
      sm=hh.map(function(v,i){var a=Math.max(0,i-9),t=0;for(var k=a;k<=i;k++)t+=hh[k];return t/(i-a+1)}),
      raw=hh.map(function(v,i){return X(i)+','+Y(v)}).join(' '),trend=sm.map(function(v,i){return X(i)+','+Y(v)}).join(' ');
    $('trspark').innerHTML='<polyline fill="none" stroke="#d97706" stroke-opacity="0.3" stroke-width="1" points="'+raw+'"/><polyline fill="none" stroke="#d97706" stroke-width="2" points="'+trend+'"/>';$('trinfo').textContent='gradient norm '+(+tr.gnorm).toFixed(2)+' - lr '+(+tr.lr).toFixed(5)+' - '+(+tr.tok_s).toFixed(0)+' tok/s'}
  var bg=s.budget||{},bb=$('budget');bb.textContent='';
  if(bg.capacity>0){c.appendChild(card('serving capacity',(+bg.serve_capacity).toFixed(0)+' tok/s',(100*bg.train_reserve).toFixed(0)+'% of '+(+bg.capacity).toFixed(0)+' kept for training'));
    $('bsub').textContent='Every node may use the model up to its share of the serving capacity ('+(+bg.serve_capacity).toFixed(1)+' tokens/s, after the '+(100*bg.train_reserve).toFixed(0)+'% reserved for training); the shares add up to '+(+bg.sum_of_budgets).toFixed(1)+'. The capacity is '+(bg.capacity_estimated?'an estimate':'set by the owner')+'. While the swarm has idle capacity a node may use more; when it is busy a node over its share is asked to wait (HTTP 429).';
    (bg.nodes||[]).forEach(function(x){var r=el('tr');td(r,x.label||x.node);td(r,(+x.rate).toFixed(1));var d=td(r,'');d.appendChild(bar([{v:Math.max(0,x.bucket||0),c:'b1'}],x.cap||0));d.appendChild(el('div','small',(+x.bucket||0).toFixed(0)+' / '+(+x.cap||0).toFixed(0)));td(r,(+x.spent||0).toFixed(0));td(r,(x.admitted||0)+' / '+(x.rejected||0));bb.appendChild(r)});
    }
  var tb=$('nodes');tb.textContent='';
  (s.nodes||[]).forEach(function(x){var r=el('tr');var a=td(r,'');a.appendChild(el('span','dot'+(x.state==='alive'?' on':'')));a.appendChild(document.createTextNode(x.label||x.name));if(x.dashboard){var lk=el('a','small',' ↗');lk.href='http://'+x.dashboard+'/ui';lk.target='_blank';lk.title='this node\'s own dashboard (the same swarm, seen through this node)';a.appendChild(lk)}
    td(r,x.address);td(r,x.located?((x.place?x.place.replace(/_/g,' ')+' ':'')+'('+x.lat.toFixed(1)+', '+x.lon.toFixed(1)+')'):'-','small');td(r,x.version||'-','small');var d=td(r,'');d.appendChild(bar([{v:x.used_bytes,c:'b1'}],x.quota_bytes));d.appendChild(el('div','small',hs(x.used_bytes)+' / '+(x.quota_bytes?hs(x.quota_bytes):'unlimited')));
    var q=td(r,'');q.appendChild(bar([{v:x.ram_weights_bytes,c:'b1'},{v:x.ram_kv_bytes,c:'b2'}],x.ram_quota_bytes));q.appendChild(el('div','small',hs(x.ram_weights_bytes)+' + '+hs(x.ram_kv_bytes)+' / '+(x.ram_quota_bytes?hs(x.ram_quota_bytes):'unlimited')));
    var t=(x.cache_hits||0)+(x.cache_misses||0);td(r,t?(100*x.cache_hits/t).toFixed(0)+'%':'-');td(r,String(x.sessions||0));
    td(r,(x.threads||0)+' thr · load '+(x.load1||0).toFixed(1)+'/'+(x.hw_threads||0));td(r,hs(x.fs_free_bytes));td(r,(x.shards||[]).join(' '),'small');tb.appendChild(r)});
  var rt=$('route');rt.textContent='';var pl=s.pipeline||{};
  if(pl.available){(pl.route||[]).forEach(function(h,i){if(i)rt.appendChild(el('span','small','→'));rt.appendChild(el('span','hop',(h.label||h.node)+' ['+h.shards.join(',')+']'))})}else{rt.appendChild(el('span','small','unavailable: '+(pl.error||'')))}
  var rq=$('reqs');rq.textContent='';var R=s.requests||{},all=(R.active||[]).map(function(x){x.state='running';return x}).concat((R.recent||[]).slice().reverse());
  if(!all.length){var r0=el('tr');td(r0,'no requests yet','small');rq.appendChild(r0)}
  all.slice(0,12).forEach(function(x){var r=el('tr');td(r,x.id);td(r,x.error?'failed: '+x.error:(x.state||'done'));td(r,String(x.prompt_tokens));td(r,String(x.new_tokens));td(r,(+x.seconds||0).toFixed(2));td(r,(+x.tok_per_s||0).toFixed(1));rq.appendChild(r)});
  var sb=$('shards');sb.textContent='';
  (s.shards||[]).forEach(function(x){var r=el('tr');td(r,x.name);td(r,String(x.version));var h2=td(r,x.health);h2.style.color=x.health==='ok'?'var(--ok)':(x.health==='degraded'?'var(--warn)':'var(--bad)');
    td(r,(x.copies||[]).map(function(k){return (k.label||k.node)+(k.fresh?'*':(k.alive?'(stale)':'(dead)'))}).join('  '),'small');sb.appendChild(r)});
}
function poll(){fetch('/status',{cache:'no-store'}).then(function(r){return r.json()}).then(function(s){safe(function(){render(s)})}).catch(function(){var h=$('health');h.textContent='unreachable';h.className='badge bad'}).then(function(){setTimeout(poll,1000)})}
if(window.__S)safe(function(){render(window.__S)});
poll();
$('go').onclick=function(){var t0=performance.now(),o=$('out');o.textContent='...';
  fetch('/v1/messages',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({max_tokens:+$('mt').value||100,temperature:+$('temp').value||0,messages:[{role:'user',content:$('prompt').value}]})})
  .then(function(r){return r.json()}).then(function(d){var dt=(performance.now()-t0)/1000;o.textContent=(d.content?d.content[0].text:JSON.stringify(d))+(d.usage?'\n\n-- '+d.usage.output_tokens+' tokens in '+dt.toFixed(2)+' s = '+(d.usage.output_tokens/dt).toFixed(1)+' tok/s':'')})
  .catch(function(e){o.textContent='error: '+e})};
</script></body></html>)HTML";
  std::string safe_json; for (char c : status_json) { if (c == '<') safe_json += "\\u003c"; else safe_json += c; }   // never let data close the <script>
  const std::string marker = "/*S*/null"; auto at = page.find(marker); if (at != std::string::npos) page.replace(at, marker.size(), safe_json);
  return page;
}

}  // namespace swarm
