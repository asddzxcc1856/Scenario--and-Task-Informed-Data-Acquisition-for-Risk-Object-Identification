"""(round 2 + visual weights, SEL2NE, user 11-29) SEL1V runs are TRAINED on s15 (user 11-28; /media/hcis-s15/ssd24/wang_carla10/fulltrain/sel1v/s15_sel1v.py) and EVALUATED here.
Loop: for every SEL2NE_<arm> (36) -> (a) while s15 is training it, touch runs/<name>/S15_RUNNING so sel2_run.ready() sees busy_elsewhere()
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
TAGS = os.environ['ABL_TAGS'].split(',')
arms = ['%s|%s_iso_s0' % (t, m) for t in TAGS for m in SS.METHODS if m != 'HERD']      # 'tag|arm'


def sh(cmd):
    return subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', H, cmd], capture_output=True, text=True, timeout=120)


def local(name):
    return os.path.join(C.VJ, 'runs', name, 'step%d.pt' % C.VJ_UPDATES)


LOGGED = set()


def main():
    SR.R.log('selv2a_s15_pull start', os.environ['ABL_TAGS'])
    while True:
        todo = [a for a in arms if not os.path.exists(os.path.join(C.P1, 'rows_cc_vjni_SEL2NVA%s_test' % a.replace('|', '_'), 'done'))]
        if not todo:
            SR.R.log('selv2a_s15_pull: all SEL2NVA evaluated'); return
        try:
            ls = set(sh('ls %s/logs' % W).stdout.split())
        except Exception as e:
            SR.R.log('selv2e_s15_pull ssh error', repr(e)); time.sleep(300); continue
        for a in todo:
            t_, a_ = a.split('|'); n = 'SEL2NVA%s_%s' % (t_, a_)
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
            if n + '.started' in ls and not os.path.exists(local(n)):
                os.makedirs(d, exist_ok=True)
                hb = os.path.join(d, 'S15_RUNNING'); open(hb, 'a').close(); os.utime(hb)           # keeps sel2_status from calling it 'stopped'
                if n not in LOGGED:
                    SR.R.log('vj train start', n, 'GPU s15 (RTX 4090)'); LOGGED.add(n)
            if os.path.exists(local(n)):
                if n + '.logdone' not in LOGGED:
                    SR.R.log('vj train done', n, 'exit 0'); LOGGED.add(n + '.logdone')
                try:
                    SR.materialize(n, json.load(open(os.path.join(S2.O, 'split_R2NVA%s_%s.json' % (t_, a_))))['clips'], C.SP['ni_windows'])
                    SR.dump(n, GPU)
                except Exception as e:
                    SR.R.log('ERROR', n, repr(e))
        time.sleep(60)


main()
