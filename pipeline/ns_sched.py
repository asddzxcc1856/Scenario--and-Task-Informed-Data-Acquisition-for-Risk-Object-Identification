"""One scheduler for all machines (user 12-04: s25 two GPUs + s15 one GPU + cp14 1-6 GPUs).
Pools:  local GPU 0, local GPU 1 (train, extract, select, evaluate) | s15 (train, over ssh) | cp14 (train, Slurm jobs, at most NS_CP14_MAX at a time).
Round-1 / round-2 plan of the two-stage protocol for every baseline: train <M>_20 (init = stage-1 model) -> evaluate -> extract features of that model -> select 30% -> train <M>_30 (init = <M>_20) -> evaluate.
Everything is idempotent (a task is done when its output exists), so the scheduler can be restarted at any time.
    python ns_sched.py plan          print the plan and what is done
    python ns_sched.py run           run it (NS_UPDATES = updates per round, default 7500; NS_CP14_MAX = Slurm jobs at once, default 6)"""
import glob, json, os, re, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ns_budget as BU
import ns_names as NM
import ns_run as N
import ns_s15 as S15
import ns_stage2 as S2
from capability import P1

UPD = int(os.environ.get('NS_UPDATES', '7500'))
CP14_MAX = int(os.environ.get('NS_CP14_MAX', '6'))
S15_MAX = int(os.environ.get('NS_S15_MAX', '1'))
CP14_PENDING_MAX = int(os.environ.get('NS_CP14_PENDING_MAX', '2'))
SEL = os.path.join(N.O, 'sel')
MAX_FAILS = 4                                # a task is given up only after 4 failed attempts (cp14 failures are often node-specific)
SEEDS = [int(x) for x in os.environ.get('NS_SEEDS', '0').split(',')]
def base(seed):                           # stage-1 model of a seed (seed 0 keeps its legacy id = Random_10_s0)
    return 'ns_rand10_s0' if seed == 0 else rid('random', 10, seed)
METHODS = ['coreset', 'sift', 'kecor', 'sead', 'sead_mean', 'vaal']
STATE = os.path.join(N.O, 'sched')
os.makedirs(STATE, exist_ok=True)


def rid(m, p, seed=0):
    return NM.run_id(m, p, seed)


def ckpt(run, u=None):
    if run is None:
        return None
    fs = glob.glob(os.path.join(N.VJ, 'runs', run, 'step*.pt'))
    return max(fs, key=lambda f: int(re.search(r'step(\d+)\.pt', f).group(1))) if fs else None


def plan():
    T = {}

    def add(**t):
        if t.get('kind') == 'train':                   # seed-major order: all runs of seed 0 first, then seed 1, ...
            t['prio'] = t['prio'] + 10 * t.get('seed', 0)
        T[t['id']] = t
    for sd in SEEDS:
      B0 = base(sd)
      if sd:                                     # seeds > 0: own random stage-1 set and model (seed 0 was trained before the scheduler existed)
        add(id='train:' + B0, kind='train', run=B0, names=os.path.join(SEL, 'random_s%d_10.json' % sd), init=None, deps=[], prio=3, seed=sd)
        for sp in ('test', 'val'):
            add(id='eval:%s:%s' % (B0, sp), kind='eval', run=B0, split=sp, deps=['train:' + B0], prio=-1)
      if not sd:                                     # seed 0's round-1 random model was trained before the scheduler existed: its evaluations are already done, listed so that dependencies resolve
        for sp in ('test', 'val'):
            add(id='eval:%s:%s' % (B0, sp), kind='eval', run=B0, split=sp, deps=[], prio=-1)
        add(id='train:' + B0, kind='train', run=B0, names=os.path.join(SEL, 'random_s0_10.json'), init=None, deps=[], prio=2, seed=0)
      for m in METHODS + ['random']:
        r20, r30 = rid(m, 20, sd), rid(m, 30, sd)
        mid = m if m != 'random' else 'random'
        s20 = ['select:%s:20:s%d' % (m, sd)] if (m != 'random' and sd) else []
        add(id='train:' + r20, kind='train', run=r20, names=os.path.join(SEL, '%s_s%d_20.json' % (mid, sd)), init=B0, deps=(['train:' + B0] if sd else []) + s20, prio=2, seed=sd)
        add(id='train:' + r30, kind='train', run=r30, names=os.path.join(SEL, '%s_s%d_30.json' % (mid, sd)), init=r20,
            deps=['select:%s:30:s%d' % (m, sd)] if m != 'random' else ['train:' + r20], prio=2, seed=sd)
        for r in (r20, r30):
            for sp in ('test', 'val'):
                add(id='eval:%s:%s' % (r, sp), kind='eval', run=r, split=sp, deps=['train:' + r], prio=-1)
        if m != 'random':
            if sd:                               # seed 0's 20% sets exist already; other seeds select 20% from their own stage-1 model
                add(id='extract:' + B0, kind='extract', run=B0, deps=['train:' + B0], prio=0)
                add(id='select:%s:20:s%d' % (m, sd), kind='select', method=m, p=20, prev_run=B0, prev_set=os.path.join(SEL, 'random_s%d_10.json' % sd), deps=['extract:' + B0], prio=0, seed=sd)
            add(id='extract:' + r20, kind='extract', run=r20, deps=['train:' + r20], prio=0)
            add(id='select:%s:30:s%d' % (m, sd), kind='select', method=m, p=30, prev_run=r20, prev_set=os.path.join(SEL, '%s_s%d_20.json' % (m, sd)), deps=['extract:' + r20], prio=0, seed=sd)
      # ---- proposed method (initial version) and its ablation: shared SCC-initialised Stage-1 model, then 20% and 30%
      I0 = NM.run_id('ours', 10, sd)
      add(id='train:' + I0, kind='train', run=I0, names=os.path.join(SEL, 'ours_s%d_10.json' % sd), init=None, deps=[], prio=2, seed=sd)
      for sp in ('test', 'val'):
          add(id='eval:%s:%s' % (I0, sp), kind='eval', run=I0, split=sp, deps=['train:' + I0], prio=-1)
      for m in ('ours', 'sccrand'):
          prev_run, prev_set = I0, os.path.join(SEL, 'ours_s%d_10.json' % sd)
          for p in (20, 30):
              r = rid(m, p, sd)
              add(id='select:%s:%d:s%d' % (m, p, sd), kind='select', method=m, p=p, prev_run=prev_run, prev_set=prev_set,
                  deps=['eval:%s:val' % prev_run] if m == 'ours' else ['train:' + prev_run], prio=0, seed=sd)
              add(id='train:' + r, kind='train', run=r, names=os.path.join(SEL, '%s_s%d_%d.json' % (m, sd, p)), init=prev_run, deps=['select:%s:%d:s%d' % (m, p, sd)], prio=2, seed=sd)
              for sp in ('test', 'val'):
                  add(id='eval:%s:%s' % (r, sp), kind='eval', run=r, split=sp, deps=['train:' + r], prio=-1)
              prev_run, prev_set = r, os.path.join(SEL, '%s_s%d_%d.json' % (m, sd, p))
      # ---- full grid (user 12-04): from round 2 every selector, and our evaluation-guided Stage 2, continues from BOTH round-1 models (random and SCC (Scenario Condition Compositions))
      def chain(mkey, B0, set0, kind):
          prev_run, prev_set = B0, set0
          for p in (20, 30):
              r = rid(mkey, p, sd)
              dep = {'feat': ['extract:' + prev_run], 'eval': ['eval:%s:val' % prev_run]}[kind]
              if kind == 'feat':
                  add(id='extract:' + prev_run, kind='extract', run=prev_run, deps=['train:' + prev_run], prio=0, seed=sd)
              add(id='select:%s:%d:s%d' % (mkey, p, sd), kind='select', method=mkey, p=p, prev_run=prev_run, prev_set=prev_set, deps=dep, prio=0, seed=sd)
              add(id='train:' + r, kind='train', run=r, names=os.path.join(SEL, '%s_s%d_%d.json' % (mkey, sd, p)), init=prev_run, deps=['select:%s:%d:s%d' % (mkey, p, sd)], prio=2, seed=sd)
              for sp in ('test', 'val'):
                  add(id='eval:%s:%s' % (r, sp), kind='eval', run=r, split=sp, deps=['train:' + r], prio=-1)
              prev_run, prev_set = r, os.path.join(SEL, '%s_s%d_%d.json' % (mkey, sd, p))
      chain('evalguided', B0, os.path.join(SEL, 'random_s%d_10.json' % sd), 'eval')
      for m in METHODS:
          chain(m + '_scc', I0, os.path.join(SEL, 'ours_s%d_10.json' % sd), 'feat')
    return T


def done(t):
    k = t['kind']
    if k == 'train':
        return ckpt(t['run']) is not None and re.search(r'step(\d+)\.pt', ckpt(t['run'])).group(1) == str(UPD)
    if k == 'extract':
        return os.path.exists(os.path.join(S2.FEAT, t['run'] + '.parquet'))
    if k == 'select':
        return os.path.exists(os.path.join(SEL, '%s_s%d_%d.json' % (t['method'], t.get('seed', 0), t['p'])))
    if k == 'eval':
        suf = '_val' if t['split'] == 'val' else ''
        return os.path.exists(os.path.join(P1, 'rows_ns_vjni_%s_test%s' % (t['run'], suf), 'done'))


def gpu_free():
    out = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10).stdout
    return {int(l.split(',')[0]): int(l.split(',')[1]) < 800 for l in out.strip().splitlines()}


class HpcDown(RuntimeError):
    pass


class Reassign(Exception):
    pass


class Sched:
    def __init__(self):
        self.T = plan()
        self.run = {}                     # task id -> dict(pool, status)
        self.fail = {}
        self.lock = threading.Lock()
        self.log_f = os.path.join(STATE, 'sched.log')

    def log(self, *a):
        with open(self.log_f, 'a') as f:
            f.write(time.strftime('%F %T ') + ' '.join(str(x) for x in a) + '\n')

    # ------------------------------------------------------------ executors (blocking, one thread each)
    def exec_local(self, t, gpu):
        k = t['kind']
        if k == 'train':
            N.train(t['run'], json.load(open(t['names'])), gpu, UPD, init_from=t['init'], seed=t.get('seed', 0))
        elif k == 'extract':
            S2.extract(t['run'], gpu)
        elif k == 'select':
            env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(gpu))
            rc = subprocess.call([N.VPY, os.path.join(HERE, 'ns_stage2.py'), 'select', t['method'], str(t['p']), t['prev_run'], t['prev_set'], str(t.get('seed', 0))], env=env,
                                 stdout=open(os.path.join(N.O, 'logs', 'select_%s_%d_s%d.log' % (t['method'], t['p'], t.get('seed', 0))), 'a'), stderr=subprocess.STDOUT)
            if rc:
                raise RuntimeError('select failed')
        elif k == 'eval':
            if t['split'] == 'val':
                N.evaluate(t['run'], gpu, test=N.NS + '/VAL/val/', testni=N.NS + '/VALNI/val/', suffix='_val')
            else:
                N.evaluate(t['run'], gpu)

    def pulled(self, t):
        d = os.path.join(N.VJ, 'runs', t['run'])
        json.dump(dict(cfg=dict(updates=UPD, host='remote')), open(d + '/run.json', 'w'))
        json.dump(sorted(json.load(open(t['names']))), open(os.path.join(N.O, 'data_%s.json' % t['run']), 'w'))

    def exec_s15(self, t):
        names = json.load(open(t['names']))
        if 'x' in S15.sh('test -e %s/ns/jobs/%s.json && (test -e %s/ns/logs/%s.started || test -e %s/ns/out/%s.done) && echo x' % ((S15.W, t['run']) * 3)):
            self.log('adopt existing s15 job', t['run'])
        else:
            S15.submit(t['run'], names, UPD, t['init'], ev=None, seed=t.get('seed', 0))
        while True:
            time.sleep(60)
            o = S15.sh('test -f %s/ns/out/%s.done && echo D; test -f %s/ns/out/%s.failed && echo F' % (S15.W, t['run'], S15.W, t['run']))
            if 'F' in o:
                raise RuntimeError('s15 job failed')
            if 'D' in o:
                break
        d = os.path.join(N.VJ, 'runs', t['run']); os.makedirs(d, exist_ok=True)
        S15.scp('%s:%s/ns/out/%s.pt' % (S15.H, S15.W, t['run']), os.path.join(d, 'step%d.pt' % UPD))
        self.pulled(t)

    @staticmethod
    def hpc(fn, *args, tries=6):
        err = ''
        for k in range(tries):                       # the login node sometimes times out: retry with growing pauses before giving up
            try:
                r = subprocess.run(['/usr/bin/python3', os.path.join(HERE, 'ns_hpc.py'), fn, json.dumps(args)], capture_output=True, text=True, timeout=900)
            except subprocess.TimeoutExpired:
                err = 'timeout'; continue
            if not r.returncode:
                return json.loads(r.stdout.strip().splitlines()[-1])
            err = (r.stderr or r.stdout)[-300:]
            time.sleep(30 * (k + 1))
        raise HpcDown('hpc %s failed after %d tries: %s' % (fn, tries, err))

    def exec_cp14(self, t):
        names = json.load(open(t['names']))
        job = dict(run=t['run'], names=names, updates=UPD, init_from=t['init'], eval=None, seed=t.get('seed', 0))
        st0 = None
        for _ in range(20):                          # wait out a login-node outage (up to ~1 h) instead of failing the task
            try:
                st0 = self.hpc('state', t['run']); break
            except HpcDown:
                self.log('hpc unreachable before submit', t['run']); time.sleep(120)
        else:
            raise HpcDown('hpc unreachable for 1 h')
        if st0 in ('PENDING', 'RUNNING', 'COMPLETED'):
            self.log('adopt existing cp14 job', t['run'])
        else:
            jid = self.hpc('submit', job, ckpt(t['init']))
            self.log('sbatch', t['run'], jid)
        while True:
            time.sleep(30)
            if self.run[t['id']].get('reassign'):          # a local / s15 slot is free: take the job out of the Slurm queue and run it there
                self.hpc('cancel', t['run'])
                raise Reassign()
            try:
                st = self.hpc('state', t['run'])
            except HpcDown as e:                     # an outage of the login node is not a failure of the job: keep waiting
                self.log('hpc unreachable while polling', t['run'])
                continue
            self.run[t['id']]['hpc_state'] = st
            if st == 'RUNNING':                      # a Slurm job that runs for 20 min without ever starting to train is stuck: cancel it so that the task is retried elsewhere
                self.run[t['id']].setdefault('t_run', time.time())
                if time.time() - self.run[t['id']]['t_run'] > 1200:
                    try:
                        ok = self.hpc('has_events', t['run'], tries=2)
                    except HpcDown:
                        ok = True
                    if not ok:
                        self.hpc('cancel', t['run'])
                        raise RuntimeError('cp14 job stuck: running 20 min without any training output')
            if st == 'COMPLETED':
                break
            if st == 'FAILED' or (st is None and time.time() - self.run[t['id']]['t0'] > 300):
                raise RuntimeError('cp14 job ended without output (%s)' % st)
        d = os.path.join(N.VJ, 'runs', t['run']); os.makedirs(d, exist_ok=True)
        self.hpc('fetch', t['run'], os.path.join(d, 'step%d.pt' % UPD))
        self.pulled(t)

    def start(self, t, pool):
        r = self.run[t['id']] = dict(pool=pool, status='running', t0=time.time())

        def go():
            try:
                self.log('start', t['id'], '@', pool)
                if pool == 'cp14':
                    self.exec_cp14(t)
                elif pool == 's15':
                    self.exec_s15(t)
                elif pool == 'local':
                    N.train(t['run'], json.load(open(t['names'])), 0, UPD, init_from=t['init'], seed=t.get('seed', 0))      # waits for the running process (see ns_run.train)
                elif pool.startswith('ev'):
                    self.exec_local(t, int(pool[2:]))
                else:
                    self.exec_local(t, int(pool[3:]))
                r['status'] = 'done'
                self.log('done', t['id'], '@', pool, '%.0f min' % ((time.time() - r['t0']) / 60))
            except Reassign:
                self.log('reassign', t['id'], 'cancelled in the Slurm queue, runs on a free local / s15 slot')
                del self.run[t['id']]
                return
            except Exception as e:
                r['status'] = 'failed'
                self.fail[t['id']] = self.fail.get(t['id'], 0) + 1
                self.log('FAILED', t['id'], '@', pool, repr(e)[:200])
        threading.Thread(target=go, daemon=True).start()

    # ------------------------------------------------------------ main loop
    def ready(self):
        out = []
        for i, t in self.T.items():
            if i in self.run and self.run[i]['status'] == 'running':
                continue
            if done(t) or self.fail.get(i, 0) >= MAX_FAILS:
                continue
            if all(done(self.T[d]) for d in t['deps']):
                out.append(t)
        return sorted(out, key=lambda t: (t['prio'], t['id']))

    def free_local(self):
        busy = {r['pool'] for r in self.run.values() if r['status'] == 'running'}
        gf = gpu_free()
        return [('gpu%d' % g) for g in (0, 1) if 'gpu%d' % g not in busy and gf.get(g, False)]

    def where_running(self, run):
        """Pool that already executes this training (after a scheduler restart): local process -> 'local', s15 job started and not finished -> 's15', Slurm job -> 'cp14'."""
        if subprocess.run(['pgrep', '-f', r'train\.py --config .* --id %s( |$)' % re.escape(run)], capture_output=True).stdout.strip():
            return 'local'
        try:
            if 'x' in S15.sh('test -e %s/ns/logs/%s.started && ! test -e %s/ns/out/%s.done && ! test -e %s/ns/out/%s.failed && echo x' % ((S15.W, run) * 3)):
                return 's15'
            if self.hpc('state', run, tries=1) in ('PENDING', 'RUNNING'):
                return 'cp14'
        except Exception:
            try:                                     # HPC unreachable: if this run was submitted and never finished, it is still there
                lg = open(self.log_f).read()
                if re.search(r'sbatch %s \d+' % re.escape(run), lg) and not os.path.exists(os.path.join(N.VJ, 'runs', run, 'step%d.pt' % UPD)):
                    return 'cp14'
            except Exception:
                pass
        return None

    def eval_gpu(self):
        busy = {r['pool'] for r in self.run.values() if r['status'] == 'running'}
        mem = {int(l.split(',')[0]): int(l.split(',')[1]) for l in subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10).stdout.strip().splitlines()}
        for g in (1, 0):
            if 'ev%d' % g not in busy and mem.get(g, 99999) < 15000:
                return 'ev%d' % g
        return None

    def count(self, pool):
        return sum(1 for r in self.run.values() if r['pool'] == pool and r['status'] == 'running')

    def tick(self):
        global CP14_MAX, S15_MAX, CP14_PENDING_MAX                       # pool sizes can be changed while running: write {"cp14": 6, "s15": 1} to sched/pools.json
        try:
            pl = json.load(open(os.path.join(STATE, 'pools.json')))
            CP14_MAX, S15_MAX = int(pl.get('cp14', CP14_MAX)), int(pl.get('s15', S15_MAX))
            CP14_PENDING_MAX = int(pl.get('cp14_pending', CP14_PENDING_MAX))
        except Exception:
            pass
        rd = self.ready()
        # a job that waits in the Slurm queue while a local / s15 slot is free (and is more urgent than every ready task) is moved there
        slot_free = bool(self.free_local()) or self.count('s15') < S15_MAX
        pend = [(self.T[i]['prio'], i) for i, r in self.run.items() if r['pool'] == 'cp14' and r['status'] == 'running' and r.get('hpc_state') == 'PENDING'
                and time.time() - r['t0'] > 180 and not r.get('reassign')]
        best_ready = min([x['prio'] for x in rd if x['kind'] == 'train'] or [10 ** 9])
        if slot_free and pend and min(pend)[0] < best_ready:
            self.run[min(pend)[1]]['reassign'] = True
        for t in rd:
            if t['kind'] == 'train' and t['run'] not in getattr(self, 'adopted', set()):
                where = self.where_running(t['run'])
                if where:
                    self.adopted = getattr(self, 'adopted', set()) | {t['run']}
                    self.start(t, where); continue
            if t['kind'] == 'train':
                fl = self.free_local()                                  # order: free local GPU, then s15, then cp14 (whose queue can be long)
                if fl:
                    self.start(t, fl[0]); continue
                if self.count('s15') < S15_MAX:
                    self.start(t, 's15'); continue
                pend = sum(1 for r in self.run.values() if r['pool'] == 'cp14' and r['status'] == 'running' and r.get('hpc_state') in (None, 'PENDING'))
                if self.count('cp14') < CP14_MAX and pend < CP14_PENDING_MAX:      # a job waiting in the Slurm queue must not block the other machines
                    self.start(t, 'cp14')
                continue
            if t['kind'] in ('eval', 'extract', 'select'):                          # evaluate right after training: share a GPU with a running training (one evaluation per GPU at a time)
                ev = self.eval_gpu()
                if ev:
                    self.start(t, ev)
                continue
            fl = self.free_local()
            if fl:
                self.start(t, fl[0])
        st = dict(time=time.strftime('%F %T'), updates=UPD, cp14_max=CP14_MAX,
                  tasks=[dict(id=i, kind=t['kind'], done=done(t), pool=self.run.get(i, {}).get('pool'), status=self.run.get(i, {}).get('status'), fails=self.fail.get(i, 0)) for i, t in self.T.items()])
        json.dump(st, open(os.path.join(STATE, 'status.json'), 'w'))
        return all(done(t) or self.fail.get(i, 0) >= MAX_FAILS for i, t in self.T.items())


if __name__ == '__main__':
    s = Sched()
    if sys.argv[1] == 'plan':
        for i, t in s.T.items():
            print('%-34s %-8s deps=%s %s' % (i, t['kind'], ','.join(t['deps']) or '-', 'DONE' if done(t) else ''))
    else:
        s.log('scheduler start, updates per round', UPD, 'cp14 max', CP14_MAX)
        while not s.tick():
            time.sleep(20)
        s.log('all tasks finished')
