"""Core-Set (Sener & Savarese, ICLR 2018) = the greedy k-center solver the official repo points to (google/active-learning kcenter_greedy.py, saved
unchanged as z_Reference/repos/google_kcenter_greedy.py).  Only the base class `SamplingMethod` is stubbed (it lives in a Google package we do not need).
Evidence level: OFFICIAL (greedy solver).  The robust k-center MIP (ozansener/active_learning_coreset coreset/full_solver_gurobi.py) is NOT used: the repo script is
unfinished (undefined `UB`, hard-coded sizes) and needs a Gurobi licence.
  rank(feat, labeled, n) -> ordered indices of n distinct UNLABELLED rows (the order in which the greedy solver picks them)."""
import importlib.util, sys, types
import numpy as np

SRC = '/media/hcis-s25/data/wang/RiskBench/Brake/iso34504_tags/composition/refm/official/vendor/kcenter_greedy_numpy2.py'   # upstream file with ONE changed line (the final print, numpy>=2 cannot format a 1-element array); selection code untouched


def _load():
    m = types.ModuleType('sampling_methods'); sd = types.ModuleType('sampling_methods.sampling_def')

    class SamplingMethod(object):
        def __init__(self, X, y, seed, **kw):
            self.X = X; self.y = y

        def flatten_X(self):
            return self.X.reshape(self.X.shape[0], -1)
    sd.SamplingMethod = SamplingMethod
    sys.modules.setdefault('sampling_methods', m); sys.modules.setdefault('sampling_methods.sampling_def', sd)
    spec = importlib.util.spec_from_file_location('google_kcenter_greedy', SRC)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.kCenterGreedy


def rank(feat, labeled, n, seed=0, **kw):
    kc = _load()(np.asarray(feat, dtype=np.float32), None, seed)
    return np.array(kc.select_batch_(None, [int(i) for i in labeled], n))
