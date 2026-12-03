"""python ns_queue.py <gpu> <run>:<names.json> ...   runs train+evaluate for each entry in order on one GPU (skips finished ones)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, ns_run as N
gpu = int(sys.argv[1])
for it in sys.argv[2:]:
    run, f = it.split(':', 1)
    N.train(run, json.load(open(f)), gpu)
    N.evaluate(run, gpu)
