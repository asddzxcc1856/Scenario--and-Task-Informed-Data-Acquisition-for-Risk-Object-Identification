"""Reference run for the cross-host equivalence check: python ns_verify_run.py <gpu>   (S10 set, 300 updates from pretrained, seed 0, same recipe)"""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ns_run as N
names = json.load(open(N.O + '/sel/random_s0_10.json'))
N.train('verify_s10_u300', names, int(sys.argv[1]), updates=300)
