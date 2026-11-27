# step29c: VGG-8 / CIFAR-10 at sigma_w = 0.15 (R = 10.5) for 2000 steps, read-backs along the run,
#          plus the half-life of every VGG-8 run (first logged step at which half the headroom is lost).
# Approximate run time on an L4: 4 min.
import os, json, glob, math, time, pickle, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
exec(open('/content/step29b.py').read().split('rows = []')[0])     # reuse everything defined in step29 / step29b
OUT = f'{ROOT}/results/paper7_step29'
data = load_cifar('cifar10'); p1 = json.load(open(f'{OUT}/vgg8_cifar10_R.json')); nm = p1['norm']; A = p1['A']
r = run_long('cifar10', 0.15, 2000, 'high', data, nm, A)

def half_life(res, chance):
    A = res['A']; pts = [(0, 0.0)] + [(c['step'], (A - c['acc2000']) / (A - chance)) for c in res['curve']]
    for (s0, f0), (s1, f1) in zip(pts[:-1], pts[1:]):
        if f1 >= 0.5: return s0 + (s1 - s0) * (0.5 - f0) / (f1 - f0)
    return None
print('\n==== VGG-8 half-lives (step at which half the headroom is lost) ====')
for f in sorted(glob.glob(f'{OUT}/vgg8_*_s0.*json')):
    res = json.load(open(f)); ch = 10 if res['dataset'] == 'cifar10' else 1
    if not res.get('curve'): continue
    hl = half_life(res, ch); last = res['curve'][-1]
    print(f"{os.path.basename(f):42s} sigma_w {res['sigma_w']:.3f}  steps {last['step']:5d}  final lost {(res['A'] - res['C_dig']) / (res['A'] - ch):.2f}  half-life {'> ' + str(last['step']) if hl is None else f'{hl:.0f}'}")
