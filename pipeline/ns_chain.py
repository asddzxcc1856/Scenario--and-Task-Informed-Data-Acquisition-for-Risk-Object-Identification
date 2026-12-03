"""python ns_chain.py <gpu> wait:<run> run:<run>:<names.json> ...
wait: block until runs/<run>/step7500.pt exists (the run is being trained by another process), then evaluate it on this GPU.
run: train (7,500 updates) + evaluate."""
import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ns_run as N
gpu = int(sys.argv[1])
for it in sys.argv[2:]:
    kind, rest = it.split(':', 1)
    if kind == 'evalval':                      # dev evaluation on the validation maps (map 5): evalval:<run>
        N.evaluate(rest, gpu, test=N.NS + '/VAL/val/', testni=N.NS + '/VALNI/val/', suffix='_val')
    elif kind == 'runu':                       # convergence study: runu:<run>:<names.json>:<updates>  (from pretrained, evaluated on VAL only)
        run, f, u = rest.split(':')
        N.train(run, json.load(open(f)), gpu, updates=int(u))
        N.evaluate(run, gpu, test=N.NS + '/VAL/val/', testni=N.NS + '/VALNI/val/', suffix='_val')
    elif kind == 'waitval':                    # waitval:<run>:<updates> = wait for runs/<run>/step<updates>.pt, then evaluate on the validation maps
        run, u = rest.split(':')
        while not os.path.exists(os.path.join(N.VJ, 'runs', run, 'step%s.pt' % u)):
            time.sleep(30)
        time.sleep(20)
        N.evaluate(run, gpu, test=N.NS + '/VAL/val/', testni=N.NS + '/VALNI/val/', suffix='_val')
    elif kind == 'wait':
        while not os.path.exists(os.path.join(N.VJ, 'runs', rest, 'step7500.pt')):
            time.sleep(30)
        time.sleep(20)
        N.evaluate(rest, gpu)
    else:
        parts = rest.split(':')
        run, f = parts[0], parts[1]
        init = parts[2] if len(parts) > 2 else None   # run:<run>:<names.json>[:<init_run>] = continue training from <init_run>'s last weights (fresh optimizer)
        N.train(run, json.load(open(f)), gpu, init_from=init)
        N.evaluate(run, gpu)
