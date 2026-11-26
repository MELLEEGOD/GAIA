"""Bounded server counters and a self-contained local control page."""

from threading import Lock


class ServerMetrics:
    def __init__(self):
        self.lock = Lock()
        self.counters = {name: 0 for name in ("requests", "requests_completed", "requests_cancelled",
                                            "requests_failed", "requests_rejected", "generated_tokens")}
        self.summaries = {name: [0, 0.0] for name in ("ttft_seconds", "itl_seconds")}
        self.decode_rate = 0.0

    def increment(self, name):
        with self.lock:
            self.counters[name] += 1

    def observe(self, name, seconds):
        with self.lock:
            self.summaries[name][0] += 1
            self.summaries[name][1] += seconds

    def decoded(self, count, seconds):
        if count > 0 and seconds > 0:
            with self.lock:
                self.decode_rate = count / seconds

    def render(self, status, queue_depth, patch_count):
        rows = []
        with self.lock:
            for name, value in self.counters.items():
                metric = "council_" + name + "_total"
                rows.extend((f"# TYPE {metric} counter", f"{metric} {value}"))
            for name, (count, total) in self.summaries.items():
                metric = "council_" + name
                rows.extend((f"# TYPE {metric} summary", f"{metric}_count {count}", f"{metric}_sum {total:.9f}"))
            rate = self.decode_rate
        cache = status["session_cache"]
        gauges = dict(queue_depth=queue_depth, active_requests=int(status["generating"]),
                      active_sessions=cache["active_sessions"], offloaded_sessions=cache["offloaded_sessions"],
                      host_bytes=cache["host_bytes"], resident_rings=len(status["resident_rings"]),
                      host_compression_ratio=cache["host_compression_ratio"], host_saved_bytes=cache["host_saved_bytes"],
                      leased_rings=len(status["leased_rings"]), decode_tokens_per_second=rate)
        gauges.update({"vram_" + name + "_bytes": value for name, value in status["vram_bytes"].items()})
        speculative = status.get('speculative', {})
        gauges.update({'speculative_' + name: speculative[name] for name in ('acceptance_rate', 'tokens_per_step') if name in speculative})
        for name, value in gauges.items():
            metric = "council_" + name
            rows.extend((f"# TYPE {metric} gauge", f"{metric} {value}"))
        for name, value in dict(prefix_hits=cache["prefix_hits"], prefix_misses=cache["prefix_misses"],
                                session_evictions=cache["evictions"], kv_offloads=cache["offloads"],
                                kv_reloads=cache["reloads"], nrem_patches=patch_count).items():
            metric = "council_" + name + "_total"
            rows.extend((f"# TYPE {metric} counter", f"{metric} {value}"))
        for name in ('drafted', 'accepted', 'generated', 'target_steps'):
            if name in speculative:
                metric = 'council_speculative_' + name + '_total'
                rows.extend((f'# TYPE {metric} counter', f'{metric} {speculative[name]}'))
        return "\n".join(rows) + "\n"


DASHBOARD = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Council runtime</title><style>
:root{color-scheme:light dark;font-family:system-ui,sans-serif}body{max-width:1100px;margin:3rem auto;padding:0 1rem}
h1{margin-bottom:.4rem}.cards{display:flex;gap:1rem;flex-wrap:wrap}.card,section{border:1px solid #8886;border-radius:10px;padding:1rem;margin:1rem 0}
.card{flex:1;min-width:160px}strong{display:block;font-size:1.5rem}pre{white-space:pre-wrap;overflow-wrap:anywhere}
input,textarea,button{font:inherit;padding:.6rem;margin:.4rem 0;box-sizing:border-box}input,textarea{width:100%}button{cursor:pointer}
label{display:block}summary{cursor:pointer}#message{white-space:pre-wrap}</style>
<h1>Council runtime</h1><p id="health" role="status">Connecting…</p>
<div class="cards"><div class="card">Sessions: GPU / host<strong id="sessions">—</strong></div>
<div class="card">Rings: resident / leased<strong id="rings">—</strong></div>
<div class="card">VRAM: allocated / reserved<strong id="vram">—</strong></div></div>
<section><h2>Register a text intent</h2><form id="intent"><label>Label<input name="label" required maxlength="128"></label>
<label>Seed examples, one per line<textarea name="seeds" required rows="3"></textarea></label>
<button>Register intent</button></form><p id="message" role="status"></p></section>
<section><h2>Adapter feedback and rollback</h2><p>CPU embedding-regression updates; inspect published job status before use.</p>
<form id="feedback"><label>Ring ID<input name="ring_id" type="number" min="0" required value="0"></label>
<label>Prompt<textarea name="prompt" maxlength="4096" required></textarea></label>
<label>Target text<textarea name="target_text" maxlength="4096" required></textarea></label><button>Queue feedback</button></form>
<form id="rollback"><label>Ring ID<input name="ring_id" type="number" min="0" required value="0"></label>
<label>History version ID<input name="version" type="number" min="1" required></label><button>Queue rollback</button></form>
<p id="nrem_message" role="status"></p><pre id="nrem_history"></pre></section>
<section><details><summary>Runtime telemetry</summary><pre id="status"></pre></details></section>
<section><details><summary>Prometheus metrics</summary><pre id="metrics"></pre></details></section>
<script>
const el=id=>document.getElementById(id);
async function refresh(){try{const [s,m]=await Promise.all([fetch('/v1/council/status'),fetch('/metrics')]);
if(!s.ok||!m.ok)throw Error('Telemetry unavailable');const status=await s.json(),c=status.session_cache;
el('health').textContent=`${status.model} · ${status.backend} · queue ${status.queue.depth} / ${status.queue.max_queue}`;
el('sessions').textContent=`${c.active_sessions} / ${c.offloaded_sessions}`;
el('rings').textContent=`${status.resident_rings.length} / ${status.leased_rings.length}`;
el('vram').textContent=[status.vram_bytes.allocated,status.vram_bytes.reserved].map(n=>(n/2**30).toFixed(2)+' GiB').join(' / ');
el('status').textContent=JSON.stringify(status,null,2);el('metrics').textContent=await m.text();
el('nrem_history').textContent=JSON.stringify(status.nrem,null,2);
}catch(e){el('health').textContent=e.message;}finally{setTimeout(refresh,1500);}}
el('intent').addEventListener('submit',async event=>{event.preventDefault();const form=new FormData(event.target);
const button=event.target.querySelector('button');button.disabled=true;
try{const response=await fetch('/v1/council/intents',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({label:form.get('label'),seed_texts:form.get('seeds').split('\\n').map(s=>s.trim()).filter(Boolean)})});
el('message').textContent=JSON.stringify(await response.json(),null,2);}catch(e){el('message').textContent=e.message;}finally{button.disabled=false;}});
for(const action of ['feedback','rollback'])el(action).addEventListener('submit',async event=>{
event.preventDefault();const form=new FormData(event.target),body={ring_id:Number(form.get('ring_id'))};
if(action==='feedback'){body.prompt=form.get('prompt');body.target_text=form.get('target_text');}else body.version=Number(form.get('version'));
const button=event.target.querySelector('button');button.disabled=true;
try{const response=await fetch('/v1/council/nrem/'+action,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
el('nrem_message').textContent=JSON.stringify(await response.json(),null,2);}catch(e){el('nrem_message').textContent=e.message;}finally{button.disabled=false;}});
refresh();</script></html>"""
