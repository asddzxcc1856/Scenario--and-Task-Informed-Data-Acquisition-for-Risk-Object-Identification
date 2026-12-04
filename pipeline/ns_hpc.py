"""Executor for the lab HPC (Slurm, node cp14 with 8 x RTX 4090): stage a job, sbatch it, poll it, pull the weights back.  Password login through paramiko;
the password is read from the file named by NS_HPC_PWFILE (mode 600, never on a command line, never written to the repository).
Layout on the HPC (same as s15):  ~/RiskBench/selection_exp/{vjepa_risk, data/NSPOOL/train, ns/{jobs,out,logs,ckpt,sbatch}}   env: ~/RiskBench/envs/vjepa"""
import json, os, re, time
import paramiko

HOST, USER = 'login02.hpc.hcislab.org', 'zhihong'
BASE = '~/RiskBench/selection_exp'
PWFILE = os.environ.get('NS_HPC_PWFILE', '/tmp/claude-1000/-media-hcis-s25-data-wang-RiskBench-Brake/3de2eb9b-f26c-404f-b461-4cc28e493df6/scratchpad/hpc/.pw')
HERE = os.path.dirname(os.path.abspath(__file__))


def client():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, username=USER, password=open(PWFILE).read(), look_for_keys=False, allow_agent=False, timeout=30)
    return c


def run(cmd, timeout=90):
    c = client()
    try:
        _, o, e = c.exec_command(cmd, timeout=timeout)
        out = o.read().decode(errors='replace')
        return o.channel.recv_exit_status(), out, e.read().decode(errors='replace')
    finally:
        c.close()


def put_file(local, remote):
    c = client()
    try:
        s = c.open_sftp()
        rem = run('echo %s' % remote)[1].strip()
        s.put(local, rem)
    finally:
        c.close()


def get_file(remote, local):
    c = client()
    try:
        s = c.open_sftp()
        rem = run('echo %s' % remote)[1].strip()
        s.get(rem, local + '.part')
        os.replace(local + '.part', local)
    finally:
        c.close()


def put_text(text, remote):
    tmp = '/tmp/ns_hpc_%d.tmp' % os.getpid()
    open(tmp, 'w').write(text)
    try:
        put_file(tmp, remote)
    finally:
        os.remove(tmp)


SBATCH = '''#!/bin/bash
#SBATCH -J {run}
#SBATCH -p devq
#SBATCH -q normal
#SBATCH -w cp14
#SBATCH --gres=gpu:1
#SBATCH -c 6
#SBATCH --mem=24G
#SBATCH -t 08:00:00
#SBATCH -o {base}/ns/logs/%x_%j.out
# The home filesystem is very slow for many small files, so the environment and the needed scenarios are unpacked into the node's tmpfs (/tmp, 95 GB) for the job.
set -e
T=/tmp/zhihong_ns_$SLURM_JOB_ID
mkdir -p $T/data/NSPOOL/train
trap 'rm -rf $T' EXIT
tar xzf $HOME/RiskBench/envs/vjepa_env.tar.gz -C $T
python3 - <<PY
import json
j = json.load(open('{base}/ns/jobs/{run}.json'))
open('$T/members.txt', 'w').write(''.join('%s/%s\\n' % (n, s) for n in j['names'] for s in ('rgb_front', '2d_bbs_front', 'risk_interval_H8_new', 'risk_id.json')))
PY
tar xf $HOME/RiskBench/selection_exp/NSPOOL_train.tar -C $T/data/NSPOOL/train -T $T/members.txt
export NS_W={base} NS_PY=$T/vjepa/bin/python NS_DATA=$T/data/NSPOOL/train NS_ROOT=$T/data/NS
cd $NS_W
$NS_PY ns/ns_worker.py --run {run}
'''


def ensure_worker():
    if 'ok' not in run('test -f %s/ns/ns_worker.py && echo ok' % BASE)[1]:
        run('mkdir -p %s/ns/jobs %s/ns/out %s/ns/logs %s/ns/ckpt %s/ns/sbatch' % ((BASE,) * 5))
    put_file(os.path.join(HERE, 's15', 'ns_worker.py'), BASE + '/ns/ns_worker.py')


def submit(job, init_ckpt=None):
    """job = {run, names, updates, init_from, eval}; returns the Slurm job id (str)."""
    r = job['run']
    ensure_worker()
    if job.get('init_from') and 'ok' not in run('test -f %s/ns/ckpt/%s.pt && echo ok' % (BASE, job['init_from']))[1]:
        put_file(init_ckpt, '%s/ns/ckpt/%s.pt' % (BASE, job['init_from']))
    put_text(json.dumps(job), '%s/ns/jobs/%s.json' % (BASE, r))
    put_text(SBATCH.format(run=r, base='$HOME/RiskBench/selection_exp'), '%s/ns/sbatch/%s.sh' % (BASE, r))
    rc, out, err = run('cd %s && rm -f ns/out/%s.failed && sbatch --parsable ns/sbatch/%s.sh' % (BASE, r, r))
    m = re.search(r'(\d+)', out)
    if rc or not m:
        raise RuntimeError('sbatch failed: ' + (out + err)[:300])
    return m.group(1)


def state(run_name, jobid=None):
    """-> 'PENDING' | 'RUNNING' | 'COMPLETED' | 'FAILED' | None (unknown / not in queue and no output)"""
    rc, out, _ = run('cd %s; test -f ns/out/%s.done && echo DONE; test -f ns/out/%s.failed && echo FAILED; squeue -u $USER -n %s -h -o "%%T" 2>/dev/null | head -1' % (BASE, run_name, run_name, run_name))
    t = out.split()
    if 'DONE' in t:
        return 'COMPLETED'
    if 'FAILED' in t:
        return 'FAILED'
    for x in t:
        if x in ('PENDING', 'RUNNING', 'COMPLETING', 'CONFIGURING'):
            return 'RUNNING' if x != 'PENDING' else 'PENDING'
    return None


def has_events(run_name):
    """did training of this run start (a tfevents file exists)?  a job that runs for many minutes without one is stuck"""
    rc, out, _ = run('ls %s/vjepa_risk/runs/%s/ 2>/dev/null | grep -c events' % (BASE, run_name), 60)
    return out.strip() not in ('', '0')


def cancel(run_name):
    """cancel our own queued / running Slurm job(s) of this run name"""
    run('scancel -u $USER -n %s' % run_name)
    return True


def fetch(run_name, local_path):
    get_file('%s/ns/out/%s.pt' % (BASE, run_name), local_path)


def progress(run_name):
    """last training step / loss of a running job from its Slurm log (train.py prints nothing, so read the tfevents on the HPC)"""
    rc, out, _ = run("cd %s && $HOME/RiskBench/envs/vjepa/bin/python - <<'EOF'\nimport glob,json\nfrom tensorboard.backend.event_processing import event_accumulator as ea\nfs=sorted(glob.glob('vjepa_risk/runs/%s/events*'))\ntry:\n    a=ea.EventAccumulator(fs[-1],size_guidance={'scalars':0}); a.Reload(); s=a.Scalars('train/loss'); print(json.dumps(dict(step=s[-1].step,loss_avg5=sum(x.value for x in s[-5:])/len(s[-5:]),ups=a.Scalars('perf/updates_per_s')[-1].value)))\nexcept Exception as e:\n    print('{}')\nEOF" % (BASE, run_name), 60)
    try:
        return json.loads(out.strip().splitlines()[-1])
    except Exception:
        return {}


def scalars(run_name, tag='train/loss'):
    """all (step, value) of a tfevents scalar of a job that trained on the HPC"""
    rc, out, _ = run("cd %s && $HOME/RiskBench/envs/vjepa_env_py/bin/python - <<'EOF'\nEOF" % BASE, 5) if False else (0, '', '')
    code = ("import glob,json\nfrom tensorboard.backend.event_processing import event_accumulator as ea\nfs=sorted(glob.glob('vjepa_risk/runs/%s/events*'))\n"
            "a=ea.EventAccumulator(fs[-1],size_guidance={'scalars':0}); a.Reload(); print(json.dumps([(x.step,x.value) for x in a.Scalars('%s')]))" % (run_name, tag))
    # tensorboard is only inside the packed environment: run it on a compute node through srun in a tmpfs copy is overkill -> use the login node's system python if it has tensorboard
    rc, out, err = run("cd %s && python3 - <<'EOF'\n%s\nEOF" % (BASE, code), 120)
    return json.loads(out.strip().splitlines()[-1]) if rc == 0 and out.strip() else None


if __name__ == '__main__':
    # CLI so that callers without paramiko (the conda envs) can use it:  /usr/bin/python3 ns_hpc.py <function> '<json list of arguments>'  -> JSON on stdout
    import sys
    print(json.dumps(globals()[sys.argv[1]](*json.loads(sys.argv[2] if len(sys.argv) > 2 else '[]'))))
