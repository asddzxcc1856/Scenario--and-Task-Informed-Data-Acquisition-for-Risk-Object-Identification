"""SEL1V runs are TRAINED on s15 (user 11-28; /media/hcis-s15/ssd24/wang_carla10/fulltrain/sel1v/s15_sel1v.py) and EVALUATED here.
Loop: for every SEL1V_<arm> (36) -> (a) while s15 is training it, touch runs/<name>/S15_RUNNING so sel2_run.ready() sees busy_elsewhere()
and does NOT start a duplicate on s25; (b) when s15 wrote <name>.done, copy step7500.pt back, then sel2_run.do(1,'v1',arm) (materialize on
s25 for the records, training skipped because the checkpoint exists, dump on the fixed test root). Restart-safe."""
import os, subprocess, sys, time, json
sys.argv = sys.argv[:1]
import sel2_run as S2
import cc_run as C
SR, SS = S2.SR, S2.SS
H = 'hcis-s15@140.113.240.54'
W = '/media/hcis-s15/ssd24/wang_carla10/fulltrain'
GPU = int(os.environ.get('SELV_PULL_GPU', '1'))
arms = ['%s_%s_s%d' % (m, v, s) for s in SR.SEEDS for m in SS.METHODS for v in ('iso', 'isoK')]


def sh(cmd):
    return subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', H, cmd], capture_output=True, text=True, timeout=120)


def local(name):
    return os.path.join(C.VJ, 'runs', name, 'step%d.pt' % C.VJ_UPDATES)


def main():
    SR.R.log('selv_s15_pull start')
    while True:
        todo = [a for a in arms if not os.path.exists(os.path.join(C.P1, 'rows_cc_vjni_SEL1V_%s_test' % a, 'done'))]
        if not todo:
            SR.R.log('selv_s15_pull: all 36 SEL1V evaluated'); return
        try:
            ls = set(sh('ls %s/logs' % W).stdout.split())
        except Exception as e:
            SR.R.log('selv_s15_pull ssh error', repr(e)); time.sleep(300); continue
        for a in todo:
            n = 'SEL1V_' + a
            d = os.path.join(C.VJ, 'runs', n)
            if n + '.failed' in ls:
                SR.R.log('ERROR s15 training failed', n)
            if not os.path.exists(local(n)):
                if n + '.done' in ls:
                    os.makedirs(d, exist_ok=True)
                    tmp = local(n) + '.part'
                    rc = subprocess.call(['scp', '-q', '%s:%s/vjepa_risk/runs/%s/step%d.pt' % (H, W, n, C.VJ_UPDATES), tmp])
                    if rc == 0 and os.path.getsize(tmp) > 1e6:
                        os.rename(tmp, local(n))
                        SR.R.log('pulled from s15', n)
                elif n + '.started' in ls:
                    os.makedirs(d, exist_ok=True)
                    open(os.path.join(d, 'S15_RUNNING'), 'a').close(); os.utime(os.path.join(d, 'S15_RUNNING'))
            if os.path.exists(local(n)):
                try:
                    S2.do(1, 'v1', a, GPU)
                except Exception as e:
                    SR.R.log('ERROR', n, repr(e))
        time.sleep(300)


main()
