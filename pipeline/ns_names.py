"""Official names (as in the papers) for the methods, and the run-id scheme.  User 12-03: use the papers' official names, in the form common in papers.
New run id = <Method>_<p>_s<seed>, e.g. Core-Set_20_s0, KECOR_30_s0 (p = budget in % of the training frames; the 10% run is the shared Random stage-1 set).
Legacy ids (ns_*, nc_*, cv_*) keep their files and checkpoints; `display()` maps them to readable names."""
import re

# id used inside the code -> (official name, paper)
METHODS = {
    'random':   ('Random', None),
    'coreset':  ('Core-Set', 'Sener & Savarese, ICLR 2018'),
    'vaal':     ('VAAL', 'Sinha et al., ICCV 2019'),
    'sift':     ('SIFT', 'Huebotter et al., ICLR 2025 (activeft library)'),
    'kecor':    ('KECOR', 'Luo et al., ICCV 2023'),
    'sead':     ('SEAD', 'Jiang et al., 2025 (feature shift summed over a scenario, paper Eq. 3)'),
    'coreset_iso': ('Core-Set-ISO', 'Core-Set selecting from the ISO-initialised round-1 model'),
    'sift_iso': ('SIFT-ISO', 'SIFT from the ISO-initialised round-1 model'),
    'kecor_iso': ('KECOR-ISO', 'KECOR from the ISO-initialised round-1 model'),
    'vaal_iso': ('VAAL-ISO', 'VAAL from the ISO-initialised round-1 model'),
    'sead_iso': ('SEAD-ISO', 'SEAD from the ISO-initialised round-1 model'),
    'sead_mean_iso': ('SEAD-mean-ISO', 'SEAD-mean from the ISO-initialised round-1 model'),
    'evalguided': ('Eval-Guided', 'evaluation-guided Stage 2 applied to the random round-1 model (our Stage 2 without the ISO Stage 1)'),
    'ours': ('Ours', 'ISO-aware Stage 1 + evaluation-guided Stage 2 (initial version)'),
    'isorand': ('ISO-Random', 'ISO-aware Stage 1 + random Stage 2 (ablation of Ours)'),
    'sead_mean': ('SEAD-mean', 'SEAD with the feature shift averaged over a scenario (length-normalised variant)'),
    'vfmsel':   ('Subset Selection', 'Keser et al., IEEE IV 2025'),
}


def method_name(m):
    return METHODS[m][0]


def run_id(method, p, seed=0):
    return '%s_%d_s%d' % (method_name(method), p, seed)


LEGACY = {
    'ns_rand10_s0': 'Random 10% (stage 1 model)', 'ns_rand20_s0': 'Random 20% (from pretrained, windows budget)', 'ns_rand30_s0': 'Random 30% (from pretrained)',
    'ns_full': 'Full training set (7,500 updates)', 'ns_coreset20_s0': 'Core-Set 20% (from pretrained, windows budget)', 'ns_sift20_s0': 'SIFT 20% (from pretrained, windows budget)',
}


def display(run):
    if run in LEGACY:
        return LEGACY[run]
    m = re.match(r'cv_s(\d+)_u(\d+)$', run)
    if m:
        return 'Convergence: %s, %s updates' % ('Random %s%%' % m.group(1) if m.group(1) != 'full' else 'full', format(int(m.group(2)), ','))
    m = re.match(r'cv_(full)_u(\d+)$', run)
    if m:
        return 'Convergence: full set, %s updates' % format(int(m.group(2)), ',')
    return re.sub(r'^SIFT', 'ActiveFT', run).replace('_', ' ')   # run ids keep 'SIFT' (checkpoints), the paper name is ActiveFT (user 12-04)
