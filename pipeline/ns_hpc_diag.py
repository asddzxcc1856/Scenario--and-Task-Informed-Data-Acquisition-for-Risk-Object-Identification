"""Diagnose cp14 (user 12-04): N identical short jobs (same scenarios, 300 updates, from the pretrained encoder), each logging before training which GPU it got
(CUDA_VISIBLE_DEVICES / SLURM_JOB_GPUS / UUID), how much memory was already in use on it, and the result of a bf16 stress test of the GPU; the training result decides pass / fail.
    /usr/bin/python3 ns_hpc_diag.py submit <n>      /usr/bin/python3 ns_hpc_diag.py report"""
import json, os, re, sys, time
import ns_hpc as H
BASE = H.BASE
STRESS = r'''import torch, time
t = time.time(); bad = 0; n = 0
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
while time.time() - t < 15:
    y = x @ x
    torch.cuda.synchronize()
    n += 1
    if not torch.isfinite(y).all().item():
        bad += 1
    x = (y / (y.abs().max() + 1e-3)).to(torch.bfloat16)
print("STRESS matmuls", n, "non-finite", bad)'''
TEMPLATE = H.SBATCH.replace('{base}/ns/logs/%x_%j.out', '{base}/ns/diag/%x_%j.out').replace(
    '$NS_PY ns/ns_worker.py --run {run}', '''echo "DIAG host=$(hostname) job=$SLURM_JOB_ID CVD=$CUDA_VISIBLE_DEVICES SLURM_JOB_GPUS=$SLURM_JOB_GPUS SLURM_STEP_GPUS=$SLURM_STEP_GPUS start=$(date +%T)"
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader | sed 's/^/DIAG gpu_before /'
cat > $T/stress.py <<'PYS'
''' + STRESS + '''
PYS
$NS_PY $T/stress.py 2>&1 | sed 's/^/DIAG /'
$NS_PY ns/ns_worker.py --run {run}
echo "DIAG worker exit=$? end=$(date +%T)"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | sed 's/^/DIAG gpu_after /' ''')


def submit(n, start=1):
    names = json.load(open(os.path.join(os.path.dirname(__file__), 'out/newsplit/sel/ours_s1_10.json')))
    H.run('mkdir -p %s/ns/diag' % BASE)
    H.ensure_worker()
    ids = []
    for k in range(start, start + n):
        r = 'diag_%d' % k
        H.put_text(json.dumps(dict(run=r, names=names, updates=300, init_from=None, eval=None, seed=0)), '%s/ns/jobs/%s.json' % (BASE, r))
        H.put_text(TEMPLATE.format(run=r, base='$HOME/RiskBench/selection_exp'), '%s/ns/sbatch/%s.sh' % (BASE, r))
        rc, out, err = H.run('cd %s && rm -f ns/out/%s.failed ns/out/%s.done && sbatch --parsable ns/sbatch/%s.sh' % (BASE, r, r, r))
        ids.append(re.search(r'(\d+)', out).group(1))
    print('submitted', ids)


def report():
    rc, out, _ = H.run("""cd %s/ns; squeue -u $USER -h -n diag_1,diag_2,diag_3,diag_4,diag_5,diag_6,diag_7,diag_8,diag_9,diag_10,diag_11,diag_12 -o '%%j %%T'; for f in diag/diag_*.out; do echo "## $f"; grep -E '^DIAG|Assertion .input_val|RuntimeError|CUDA error|out of memory' $f | sort -u | head -14 | cut -c1-200; done; for r in diag_1 diag_2 diag_3 diag_4 diag_5 diag_6; do echo "$r: $(test -f out/$r.done && echo DONE; test -f out/$r.failed && echo FAILED)"; done""" % BASE, 90)
    print(out)


if __name__ == '__main__':
    submit(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 1) if sys.argv[1] == 'submit' else report()
