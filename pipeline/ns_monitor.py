"""Live progress page for the data-selection experiments (stdlib http.server, read-only).
    /home/hcis-s25/miniconda3/envs/vjepa/bin/python ns_monitor.py [port]        default port 8790
Shows: GPUs, running training jobs (progress, speed, ETA), every run found in vjepa_risk/runs (ns_*, nc_*, cv_*), Risk-IoU on validation / test
(only from finished evaluations), the stage-2 selection sets, and the tail of the run log.  Nothing is written, nothing is started or stopped."""
import glob, json, os, re, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ns_budget as BU
import ns_metrics as M
import ns_names as NM

VJ = '/media/hcis-s25/data/wang/RiskBench/Brake/vjepa_risk'
O = os.path.join(HERE, 'out', 'newsplit')
CACHE = {}
DOCS_ASSETS = os.path.join(HERE, '..', '..', '..', 'risk-scenario-selection', 'docs', 'assets')


def cached(key, ttl, fn):
    t = time.time()
    if key in CACHE and t - CACHE[key][0] < ttl:
        return CACHE[key][1]
    try:
        v = fn()
    except Exception as e:                      # a failing probe must not break the page
        v = {'error': str(e)[:200]}
    CACHE[key] = (t, v)
    return v


def gpus():
    out = subprocess.run(['nvidia-smi', '--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True, timeout=10).stdout
    r = []
    for l in out.strip().splitlines():
        i, n, u, mu, mt, tp = [x.strip() for x in l.split(',')]
        r.append(dict(index=int(i), name=n, util=int(u), mem=int(mu), mem_total=int(mt), temp=int(tp)))
    return r


def running():
    out = subprocess.run(['ps', '-eo', 'pid,etimes,args'], capture_output=True, text=True, timeout=10).stdout
    jobs = {}
    for l in out.splitlines():
        m = re.match(r'\s*(\d+)\s+(\d+)\s+(\S*python\S*)\s+train\.py\s+--config\s+\S+.*?\s--id\s+(\S+)(.*)$', l)   # only real training processes, not shells that mention them
        if not m:
            continue
        run, rest = m.group(4), m.group(5)
        u = re.search(r'updates=(\d+)', l)
        jobs.setdefault(run, dict(run=run, etime=int(m.group(2)), updates=int(u.group(1)) if u else None))
        jobs[run]['etime'] = max(jobs[run]['etime'], int(m.group(2)))
    return jobs


def tb(run):
    from tensorboard.backend.event_processing import event_accumulator as ea
    fs = sorted(glob.glob(os.path.join(VJ, 'runs', run, 'events*')))
    if not fs:
        return {}
    a = ea.EventAccumulator(fs[-1], size_guidance={'scalars': 0})
    a.Reload()
    tags = a.Tags().get('scalars', [])
    out = {}
    if 'train/loss' in tags:
        s = a.Scalars('train/loss')
        out['step'] = s[-1].step
        out['loss'] = s[-1].value
        out['loss_avg5'] = sum(x.value for x in s[-5:]) / len(s[-5:])
    if 'perf/updates_per_s' in tags:
        out['ups'] = a.Scalars('perf/updates_per_s')[-1].value
    return out


def run_info(run):
    d = os.path.join(VJ, 'runs', run)
    info = dict(run=run)
    try:
        cfg = json.load(open(os.path.join(d, 'run.json')))['cfg']
        info['target'] = cfg.get('updates')
    except Exception:
        info['target'] = None
    f = os.path.join(O, 'data_%s.json' % run)
    if os.path.exists(f):
        names = json.load(open(f))
        info.update(scen=len(names), frames=BU.frames(names), windows=BU.win(names))
    steps = [int(re.search(r'step(\d+)\.pt', x).group(1)) for x in glob.glob(os.path.join(d, 'step*.pt'))]
    info['done'] = bool(steps) and info['target'] is not None and max(steps) >= info['target']
    info['mtime'] = max([os.path.getmtime(x) for x in glob.glob(os.path.join(d, '*'))] or [0])
    return info


def all_runs():
    names = sorted(os.path.basename(x) for x in glob.glob(os.path.join(VJ, 'runs', '*')) if re.match(r'(ns|nc|cv)_|[A-Za-z-]+_\d+_s\d+$', os.path.basename(x)) and 'smoke' not in x.lower())
    jobs = cached('ps', 5, running)
    rows = []
    for n in names:
        i = cached('ri_' + n, 20, lambda n=n: run_info(n))
        if 'error' in i:
            continue
        if n in jobs:
            t = cached('tb_' + n, 15, lambda n=n: tb(n))
            i.update(t)
            i['status'] = 'running'
            i['etime'] = jobs[n]['etime']
            if t.get('ups') and i.get('target') and t.get('step') is not None:
                i['eta_min'] = round((i['target'] - t['step']) / max(t['ups'], 1e-6) / 60, 1)
        else:
            i['status'] = 'done' if i['done'] else 'stopped'
        for tag, suf in (('test', ''), ('val', '_val')):
            m = cached('m_%s_%s' % (n, tag), 120, lambda n=n, suf=suf: M.metrics(n, suf))
            if m and 'error' not in m:
                i[tag] = dict(riou=m['riou'], fa=m.get('fa_pred_vol'), by=m['by_type'], n=m['n_variants'], types=m.get('types'))
        rows.append(i)
    try:                                         # jobs trained on s15 (status polled by ns_s15.py loop)
        st = json.load(open(os.path.join(O, 's15', 'status.json')))
        local = {r['run'] for r in rows if r['status'] == 'running'}
        for j in st.get('jobs', []):
            if j.get('state') in ('running', 'queued', 'failed') and j.get('run') and j['run'] not in local:
                j['status'] = j['state']; j['host'] = 's15'; j['updated'] = st.get('time')
                if j.get('ups') and j.get('step') is not None:
                    j['eta_min'] = round((j['target'] - j['step']) / max(j['ups'], 1e-6) / 60, 1)
                rows.append(j)
    except Exception:
        pass
    for r in rows:
        r['label'] = NM.display(r['run'])
    return rows


def selections():
    out = []
    for f in sorted(glob.glob(os.path.join(O, 'sel', '*.info.json'))):
        try:
            out.append(json.load(open(f)))
        except Exception:
            pass
    return out


def sched():
    try:
        d = json.load(open(os.path.join(O, 'sched', 'status.json')))
        d['tasks'] = [dict(t, label=NM.display(t['id'].split(':')[1]) if t['id'].split(':')[0] in ('train', 'eval', 'extract') else t['id']) for t in d['tasks']]
        try:
            d['log'] = open(os.path.join(O, 'sched', 'sched.log')).read().splitlines()[-8:]
        except Exception:
            d['log'] = []
        return d
    except Exception:
        return None


def log_tail():
    try:
        return open(os.path.join(O, 'ns_run.log')).read().splitlines()[-14:]
    except Exception:
        return []


def status():
    return dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), gpus=cached('gpu', 5, gpus), runs=all_runs(), selections=cached('sel', 30, selections), log=log_tail(), sched=cached('sched', 10, sched),
                budget=dict(frames=BU.BUDGET_F, total_frames=BU.TOTAL_F))


PAGE = r'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Selection experiments monitor</title>
<style>:root{--bg:#fbfaf8;--fg:#1c1b19;--mut:#6a6760;--line:#dedad2;--card:#fff;--ok:#1d6b43;--run:#1f5fa8;--warn:#b3261e}
@media(prefers-color-scheme:dark){:root{--bg:#15161a;--fg:#ecebe7;--mut:#a09d95;--line:#2d2f36;--card:#1c1e24;--ok:#7bd1a0;--run:#7fb0ea;--warn:#ff8a80}}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,Segoe UI,Roboto,sans-serif}.w{max-width:1180px;margin:0 auto;padding:16px max(16px,env(safe-area-inset-left))}
h1{font-size:20px;margin:0}h2{font-size:15px;margin:22px 0 8px;color:var(--mut);text-transform:uppercase;letter-spacing:.04em}.sub{color:var(--mut)}
.g{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:10px}.c{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
.bar{height:8px;background:var(--line);border-radius:4px;overflow:hidden;margin-top:6px}.bar i{display:block;height:100%;background:var(--run)}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}
th,td{padding:6px 9px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{color:var(--mut);font-weight:600;font-size:12px}
.tw{overflow-x:auto}.run{color:var(--run);font-weight:600}.done{color:var(--ok)}.stopped,.failed{color:var(--warn)}pre{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px;overflow-x:auto;font-size:12px}
table.cfg td{white-space:normal;text-align:left;vertical-align:top}table.cfg td:first-child{font-weight:600;width:150px;white-space:nowrap}.pill{border:1px solid currentColor;border-radius:999px;padding:0 8px;font-size:12px}</style></head><body><div class="w">
<h1>Selection experiments monitor</h1><div class="sub" id="t">loading...</div>
<h2>Experimental settings</h2><div class="tw"><table class="cfg">
<tr><td>1. Task</td><td>Risk-tube prediction following the CRTP setting: 8 prediction steps over 2.0 s per object. Metric: Risk-IoU = IoU<sub>tube</sub> &times; (TC + BA)/2 (TC: temporal consistency, BA: behavioural accuracy). A missed risk object scores 0.</td></tr>
<tr><td>2. Data</td><td>RiskBench, BP/BCP map split for all four interaction types. Training: all maps except 5, 10, A6, B3 (4,314 labelled scenarios, 80,107 windows, 88,735 frames). Validation: map 5. Test: maps 10, A6, B3.</td></tr>
<tr><td>3. Model</td><td>V-JEPA 2.1 ViT-B/16 fine-tuned with LoRA. Input: three consecutive frames, temporal stride 1.</td></tr>
<tr><td>4. Selection unit and budget</td><td>Complete scenarios, never truncated or split (3-56 windows, mean 18.6). The budget is measured in total frames: a scenario with W windows costs F = W + 2 and the selected set S must satisfy sum<sub>s&isin;S</sub> F<sub>s</sub> &le; B. Cumulative budgets: 10% = 8,874, 20% = 17,747, 30% = 26,620 frames (of 88,735). Scenarios are taken in ranking order and the longest feasible ranked prefix is kept, so each round adds <i>approximately</i> 10% of the frames (never above the budget). The number of selected windows is reported as an auxiliary statistic only.</td></tr>
<tr><td>5. Stage 1 (round 1)</td><td>Two initial 10% subsets per seed, each trained once from the pretrained encoder: <b>Random</b> (Random_10_sK) and <b>Scenario Condition Compositions (SCC)</b> (Ours_10_sK; ISO 34504 compositions of risk-object type | behaviour | junction, equal frame share per composition by water-filling, random scenarios inside a composition).</td></tr>
<tr><td>5. Stage 2</td><td>Model-guided progressive selection: from round 2 every selector (Random, Core-Set, ActiveFT, KECOR, VAAL, SEAD, SEAD-mean, our evaluation-guided selector) continues from <b>both</b> round-1 models (suffix -SCC = continued from the SCC model; Ours = SCC round 1 + evaluation-guided; Eval-Guided = random round 1 + evaluation-guided; SCC-Random = SCC round 1 + random). Each adds approximately 10% of the frames per round (10% &rarr; 20% &rarr; 30%), always scoring with the model of the preceding round. Labels of unselected scenarios are never accessed during selection.</td></tr>
<tr><td>6. Training</td><td>Continual: each round starts from the previous round's weights with a freshly initialised optimizer. 7,500 updates per round, 8 windows per update, 500 warm-up updates then cosine decay, bf16. 7,500 comes from a convergence study (2,500: not converged; 15,000 and 22,500: no clear further gain).</td></tr>
<tr><td>7. Methods</td><td>Random (baseline); Core-Set (official, greedy k-center); ActiveFT (official activeft library, greedy variance reduction); KECOR (official selector); VAAL (faithful adaptation); SEAD and SEAD-mean (reconstruction from the paper); Subset Selection (not yet evaluated).</td></tr>
<tr><td>8. Evaluation</td><td>Validation = development and monitoring; test = final reporting. <b>Seeds: 5 (0-4), at least 3 required; finished seeds are averaged.</b> Each seed has its own random Stage-1 set and model, its own training seed, and its own Stage-2 selections. Results are reported as mean &plusmn; sample standard deviation over seeds; differences smaller than about 0.01-0.02 Risk-IoU are treated as inconclusive.</td></tr>
<tr><td>9. Machines</td><td>s25 (2 GPUs), s15 (1 GPU), cp14 via Slurm (not used so far). Same code, data and sorted scenario order on all machines; minor numerical differences can arise from the GPU.</td></tr>
</table></div>
<h2>GPUs</h2><div class="g" id="gpus"></div>
<h2>Running training jobs</h2><div class="g" id="jobs"></div>
<h2>Stage 1 (first round, 10%): random vs Scenario Condition Compositions (SCC) selection</h2><div class="tw"><table id="st1"></table></div>
<h2>Stage 2: each method selects the next 10% twice (20%, then 30%), retraining each round</h2><div class="tw"><table id="st2"></table></div>
<h2>Visualisations (regenerated every 10 min from the finished runs)</h2>
<div class="sub">Risk-IoU versus data budget against the 100% reference; bars with mean and std over seeds; which scenarios each strategy selects (seed 0).</div>
<div id="figs"></div>
<h2>Test results by scenario type (CRTP-paper metrics; mean &plusmn; std over finished seeds)</h2><div class="sub">Coverage = share of GT risk objects fully covered; TV = mean predicted risky steps per window (0-8; not on the scale of the paper's TV); TC, BA, Risk-IoU as in CRTP. Non-interactive has no risk object: only false-alarm TV.</div><div id="types"></div>
<h2>All evaluated runs (incl. earlier design / convergence study; mean over scenarios with risk objects)</h2><div class="tw"><table id="res"></table></div>
<h2>All runs</h2><div class="tw"><table id="runs"></table></div>
<h2>Stage-2 selections (round 1, budget in frames)</h2><div class="tw"><table id="sel"></table></div>
<h2>Scheduler (all machines: s25 GPU 0/1, s15, cp14)</h2><div class="sub" id="schedinfo"></div><div class="tw"><table id="sched"></table></div><pre id="schedlog"></pre>
<h2>Run log</h2><pre id="log"></pre>
<div class="sub" style="margin-top:14px">Read-only page. Refreshes every 15 s. Validation = map 5 (development); test = maps 10, A6, B3 (final table only; old-design runs are an ablation). Single seed: differences below ~0.01 are not interpretable.</div></div>
<script>
const f=(x,d=3)=>x==null?'':Number(x).toFixed(d);
function mm(s){return s==null?'':(s<90?Math.round(s)+' s':(s/60).toFixed(0)+' min')}
async function go(){try{const d=await (await fetch('api/status')).json();
document.getElementById('t').textContent='updated '+d.time+' | frame budgets 10/20/30% = '+Object.values(d.budget.frames).map(x=>x.toLocaleString()).join(' / ');
document.getElementById('gpus').innerHTML=d.gpus.map(g=>`<div class="c"><b>GPU ${g.index}</b> <span class="sub">${g.name}</span><div>util ${g.util}% | mem ${(g.mem/1024).toFixed(1)}/${(g.mem_total/1024).toFixed(0)} GB | ${g.temp} C</div><div class="bar"><i style="width:${g.util}%"></i></div></div>`).join('');
const run=d.runs.filter(r=>r.status=='running');
document.getElementById('jobs').innerHTML=run.length?run.map(r=>{const p=r.target&&r.step!=null?100*r.step/r.target:0;return `<div class="c"><b class="run">${r.label||r.run}</b>${r.host?' <span class="pill">'+r.host+'</span>':''} <span class="sub">${r.run} | ${r.scen||'?'} scen${r.frames?', '+r.frames.toLocaleString()+' frames':''}</span><div>${r.step??'?'} / ${r.target??'?'} updates (${p.toFixed(0)}%) | loss ${f(r.loss_avg5)} | ${f(r.ups,2)} upd/s</div><div class="sub">elapsed ${mm(r.etime)}${r.eta_min!=null?' | ETA ~'+r.eta_min+' min (+ evaluation)':''}</div><div class="bar"><i style="width:${p}%"></i></div></div>`}).join(''):'<div class="c sub">no training job is running</div>';
const byid={};d.runs.forEach(r=>byid[r.run]=r);
const cell=(r,k)=>r&&r[k]?f(r[k].riou):(r&&r.status=='running'?'<span class="run">training</span>':(r&&r.status=='queued'?'queued':'<span class="sub">-</span>'));
const SD=[0,1,2,3,4];
const agg=(ids,k)=>{const v=ids.map(i=>byid[i]&&byid[i][k]?byid[i][k].riou:null).filter(x=>x!=null);if(!v.length){return ids.some(i=>byid[i]&&byid[i].status=='running')?'<span class="run">training</span>':'<span class="sub">-</span>'}
const m=v.reduce((a,b)=>a+b,0)/v.length;const sd=v.length>1?Math.sqrt(v.reduce((a,b)=>a+(b-m)*(b-m),0)/(v.length-1)):null;return f(m)+(sd==null?'':' &plusmn; '+f(sd))+' <span class="sub">(n='+v.length+')</span>'};
const b1=s=>s==0?'ns_rand10_s0':'Random_10_s'+s;
const ids1=SD.map(b1);
const s1=byid['ns_rand10_s0'];
document.getElementById('st1').innerHTML='<tr><th>model</th><th>frames (seed 0)</th><th>windows (seed 0)</th><th>updates</th><th>VAL Risk-IoU, mean &plusmn; std over seeds</th><th>TEST Risk-IoU, mean &plusmn; std over seeds</th></tr><tr><td>Random 10% (Random_10_s{0,1,2})</td><td>'+(s1&&s1.frames!=null?s1.frames.toLocaleString():'')+'</td><td>'+(s1&&s1.windows!=null?s1.windows.toLocaleString():'')+'</td><td>'+(s1&&s1.target||'')+'</td><td>'+agg(ids1,'val')+'</td><td>'+agg(ids1,'test')+'</td></tr>'+'<tr><td>SCC 10% (Ours_10_s{0..4})</td><td></td><td></td><td>'+(s1&&s1.target||'')+'</td><td>'+agg(SD.map(s=>'Ours_10_s'+s),'val')+'</td><td>'+agg(SD.map(s=>'Ours_10_s'+s),'test')+'</td></tr>'+SD.map(s=>`<tr class="sub"><td>&nbsp;&nbsp;random, seed ${s}</td><td></td><td></td><td></td><td>${cell(byid[b1(s)],'val')}</td><td>${cell(byid[b1(s)],'test')}</td></tr>`).join('');
const MS=['Random','Core-Set','ActiveFT','KECOR','VAAL','SEAD','SEAD-mean','Eval-Guided','SCC-Random','Core-Set-SCC','ActiveFT-SCC','KECOR-SCC','VAAL-SCC','SEAD-SCC','SEAD-mean-SCC','Ours'];
const rn=m=>m.replace('ActiveFT','SIFT');const ids=(m,p)=>SD.map(s=>rn(m)+'_'+p+'_s'+s);
document.getElementById('st2').innerHTML='<tr><th rowspan="2">method</th><th colspan="2">20% (round 1), mean &plusmn; std</th><th colspan="2">30% (round 2), mean &plusmn; std</th></tr><tr><th>VAL</th><th>TEST</th><th>VAL</th><th>TEST</th></tr>'+MS.map(m=>`<tr><td>${m}</td><td>${agg(ids(m,20),'val')}</td><td>${agg(ids(m,20),'test')}</td><td>${agg(ids(m,30),'val')}</td><td>${agg(ids(m,30),'test')}</td></tr>`).join('')+'<tr><td colspan="5" class="sub" style="text-align:left">n = number of finished seeds (target 3). Std = sample standard deviation (n-1); shown once n &ge; 2.</td></tr>';
const MT=[['coverage','Coverage'],['tv','TV'],['tc','TC'],['ba','BA'],['riou','Risk-IoU']];
const aggT=(ids,ty,k)=>{const v=ids.map(i=>byid[i]&&byid[i].test&&byid[i].test.types&&byid[i].test.types[ty]?byid[i].test.types[ty][k]:null).filter(x=>x!=null);if(!v.length)return '<span class="sub">-</span>';const m=v.reduce((a,b)=>a+b,0)/v.length;const sd=v.length>1?Math.sqrt(v.reduce((a,b)=>a+(b-m)*(b-m),0)/(v.length-1)):null;return f(m)+(sd==null?'':' &plusmn; '+f(sd))};
document.getElementById('types').innerHTML=[['collision','Collision'],['interactive','Interactive'],['obstacle','Obstacle'],['non-interactive','Non-interactive (false alarms)']].map(([ty,nm])=>{const ms=ty=='non-interactive'?[['tv','False-alarm TV']]:MT;
return '<h3 style="margin:14px 0 4px">'+nm+'</h3><div class="tw"><table><tr><th rowspan="2">method</th>'+ms.map(m=>'<th colspan="2">'+m[1]+'</th>').join('')+'</tr><tr>'+ms.map(_=>'<th>20%</th><th>30%</th>').join('')+'</tr><tr><td>Round 1: Random 10%</td>'+ms.map(m=>'<td colspan="2" style="text-align:center">'+aggT(ids1,ty,m[0])+'</td>').join('')+'</tr><tr><td>Round 1: SCC 10%</td>'+ms.map(m=>'<td colspan="2" style="text-align:center">'+aggT(SD.map(s=>'Ours_10_s'+s),ty,m[0])+'</td>').join('')+'</tr>'+MS.map(mm=>'<tr><td>'+mm+'</td>'+ms.map(m=>'<td>'+aggT(ids(mm,20),ty,m[0])+'</td><td>'+aggT(ids(mm,30),ty,m[0])+'</td>').join('')+'</tr>').join('')+'</table></div>'}).join('');
const FIGS=[['budget_curves.png','Risk-IoU at 10 / 20 / 30% versus 100% training (mean and std over finished seeds; dash-dotted = 100% data with 22,500 updates, dotted = 7,500 updates)'],['bars_test.png','Stage 2 test Risk-IoU: mean and std over seeds (dots = seeds, dashed = Stage 1)'],['bars_val.png','Stage 2 validation Risk-IoU'],['topk_types.png','Which scenario types does each strategy add (share of the added frames)'],['topk_objects.png','Which risk-object types does each strategy add (heatmap, %)'],['topk_length.png','Length and number of the scenarios each strategy adds']];
const tk=Math.floor(Date.now()/600000);
if(!window._figs){window._figs=1;document.getElementById('figs').innerHTML=FIGS.map(([f,c])=>`<figure style="margin:12px 0"><img src="assets/${f}?t=${tk}" style="max-width:100%;height:auto;border:1px solid var(--line);border-radius:8px;background:#fcfcfb" alt="${c}" onerror="this.style.display='none'"><figcaption class="sub">${c}</figcaption></figure>`).join('')}
else if(window._figs!=tk){window._figs=tk;document.querySelectorAll('#figs img').forEach(i=>{i.src=i.src.replace(/\?t=\d+/,'?t='+tk)})}
const ev=d.runs.filter(r=>r.val||r.test).sort((a,b)=>a.run<b.run?-1:1);
document.getElementById('res').innerHTML='<tr><th>run</th><th>scen</th><th>frames</th><th>updates</th><th>VAL Risk-IoU</th><th>VAL FA</th><th>TEST Risk-IoU</th><th>TEST FA</th><th>TEST coll/inter/obst</th></tr>'+ev.map(r=>`<tr><td>${r.label||r.run}</td><td>${r.scen??''}</td><td>${r.frames?.toLocaleString()??''}</td><td>${r.target??''}</td><td>${f(r.val?.riou,4)}</td><td>${f(r.val?.fa,3)}</td><td>${f(r.test?.riou,4)}</td><td>${f(r.test?.fa,3)}</td><td>${r.test?['collision','interactive','obstacle'].map(k=>f(r.test.by[k],3)).join(' / '):''}</td></tr>`).join('');
document.getElementById('runs').innerHTML='<tr><th>run</th><th>status</th><th>scen</th><th>frames</th><th>windows</th><th>updates</th><th>last train loss</th><th>evaluated</th></tr>'+d.runs.map(r=>`<tr><td>${r.label||r.run}</td><td class="${r.status=='queued'?'':r.status}">${r.status}${r.host?' @'+r.host:''}</td><td>${r.scen??''}</td><td>${r.frames?.toLocaleString()??''}</td><td>${r.windows?.toLocaleString()??''}</td><td>${r.step??r.target??''}${r.status=='running'?' / '+r.target:''}</td><td>${f(r.loss_avg5)}</td><td>${[r.val?'val':'',r.test?'test':''].filter(x=>x).join(', ')}</td></tr>`).join('');
document.getElementById('sel').innerHTML='<tr><th>method</th><th>round</th><th>scenarios</th><th>added</th><th>frames</th><th>budget</th><th>under %</th><th>windows</th><th>selected with</th></tr>'+(d.selections||[]).map(s=>`<tr><td>${s.method}</td><td>${s.p}%</td><td>${s.scenarios}</td><td>${s.added}</td><td>${s.frames?.toLocaleString()}</td><td>${s.budget_frames?.toLocaleString()}</td><td>${f(s.under_pct,3)}</td><td>${s.windows?.toLocaleString()}</td><td>${s.prev_run}</td></tr>`).join('');
document.getElementById('log').textContent=d.log.join('\n');
if(d.sched){const T=d.sched.tasks;const n=k=>T.filter(t=>t.kind==k);document.getElementById('schedinfo').textContent='updates per round '+d.sched.updates+' | cp14 max '+d.sched.cp14_max+' | done '+T.filter(t=>t.done).length+' / '+T.length+' tasks | running '+T.filter(t=>t.status=='running'&&!t.done).length;
document.getElementById('sched').innerHTML='<tr><th>task</th><th>kind</th><th>machine</th><th>state</th></tr>'+T.filter(t=>t.done||t.status).map(t=>`<tr><td>${t.label||t.id}</td><td>${t.kind}</td><td>${t.pool||''}</td><td class="${t.done?'done':t.status=='failed'?'failed':'run'}">${t.done?'done':t.status}${t.fails?' (fails '+t.fails+')':''}</td></tr>`).join('');
document.getElementById('schedlog').textContent=(d.sched.log||[]).join('\n');}}catch(e){document.getElementById('t').textContent='error: '+e}}
go();setInterval(go,15000);
</script></body></html>'''


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        m = re.match(r'^/assets/([\w.-]+\.png)(\?.*)?$', self.path)
        if m and os.path.exists(os.path.join(DOCS_ASSETS, m.group(1))):
            body, ct = open(os.path.join(DOCS_ASSETS, m.group(1)), 'rb').read(), 'image/png'
        elif self.path.startswith('/api/status'):
            body = json.dumps(cached('status', 8, status)).encode()
            ct = 'application/json'
        else:
            body, ct = PAGE.encode(), 'text/html; charset=utf-8'
        self.send_response(200)
        self.send_header('Content-Type', ct)
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)


def refresh_figures():
    """every 10 min: aggregate the finished runs and redraw the figures (matplotlib lives in the system python, pandas in the vjepa env)"""
    env = dict(os.environ, NS_SEEDS='0,1,2,3,4')
    while True:
        try:
            subprocess.run([sys.executable, os.path.join(HERE, 'ns_aggregate.py')], env=env, cwd=HERE, capture_output=True, timeout=900)
            subprocess.run(['/usr/bin/python3', os.path.join(HERE, 'ns_aggregate.py'), 'plot'], env=env, cwd=HERE, capture_output=True, timeout=300)
            subprocess.run(['/usr/bin/python3', os.path.join(HERE, 'ns_topk_viz.py'), '0'], env=env, cwd=HERE, capture_output=True, timeout=300)
        except Exception:
            pass
        time.sleep(600)


if __name__ == '__main__':
    threading.Thread(target=refresh_figures, daemon=True).start()
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8790
    srv = ThreadingHTTPServer(('0.0.0.0', port), H)
    print('monitor on port', port, flush=True)
    srv.serve_forever()
