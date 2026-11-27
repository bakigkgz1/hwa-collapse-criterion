# step29b: VGG-8 follow-up. CIFAR-100 at sigma_w = 0.10 (R = 6.6) for 2000 steps with read-backs along the run;
#          400-step runs at 0.07 (R = 1.7) and 0.15 (R = 100) on CIFAR-100 and at 0.15 (R = 10.5) on CIFAR-10.
# Approximate run time on an L4: 10 min.
import os, json, glob, math, time, pickle, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
exec(open('/content/step29.py').read().split('from aihwkit.nn.conversion')[0].split('summary = {}')[0])   # reuse model, data, R helpers from step29
from aihwkit.nn.conversion import convert_to_analog
from aihwkit.simulator.configs import TorchInferenceRPUConfig, WeightModifierType
from aihwkit.inference import PCMLikeNoiseModel
from aihwkit.optim import AnalogAdam
OUT = f'{ROOT}/results/paper7_step29'
def make_analog(digital, sigma_w):
    rpu = TorchInferenceRPUConfig(); rpu.noise_model = PCMLikeNoiseModel(g_max=25.0); rpu.mapping.digital_bias = True
    if sigma_w > 0: rpu.modifier.type = WeightModifierType.ADD_NORMAL; rpu.modifier.std_dev = sigma_w; rpu.modifier.rel_to_actual_wmax = True
    return convert_to_analog(digital, rpu).to(DEV)
@torch.no_grad()
def read_back(analog, ds):
    dig = VGG8(10 if ds == 'cifar10' else 100).to(DEV)
    for name, mod in layers_of(dig):
        res = analog.get_submodule(name).get_weights(); w = res[0] if isinstance(res, (tuple, list)) else res; b = res[1] if isinstance(res, (tuple, list)) and len(res) > 1 else None
        mod.weight.copy_(w.reshape(mod.weight.shape).to(DEV))
        if b is not None and mod.bias is not None: mod.bias.copy_(b.reshape(mod.bias.shape).to(DEV))
    return dig.eval()
def run_long(ds, sigma_w, steps, tag, data, nm, A):
    name = f'vgg8_{ds}_{tag}_s{sigma_w:.3f}_{steps}'; done = f'{OUT}/{name}.json'
    if os.path.exists(done): print('done already:', name); return json.load(open(done))
    xtr, ytr, xte, yte = data; torch.manual_seed(0); np.random.seed(0)
    analog = make_analog(load_digital(ds), sigma_w); opt = AnalogAdam(analog.parameters(), lr=LR); opt.regroup_param_groups(analog)
    t0 = time.time(); analog.train(); curve = []; marks = {50, 100, 200, 300, 400, 600, 800, 1000, 1200, 1500, 2000}
    for step in range(1, steps + 1):
        idx = np.random.randint(0, len(xtr), BATCH); xb = augment(torch.from_numpy(xtr[idx]).to(DEV)); yb = torch.from_numpy(ytr[idx]).to(DEV)
        opt.zero_grad(); loss = F.cross_entropy(analog(normalize(xb, nm)), yb); loss.backward(); opt.step()
        if step in marks:
            dig = read_back(analog, ds); acc = accuracy(dig, xte, yte, nm, n=2000); analog.train()
            curve.append({'step': step, 'acc2000': acc, 'loss': float(loss)}); print(f'  {name} step {step:4d}  acc(2000) {acc:6.2f}  loss {float(loss):.4f}', flush=True)
    C_dig = accuracy(read_back(analog, ds), xte, yte, nm)
    res = {'name': name, 'dataset': ds, 'sigma_w': sigma_w, 'steps': steps, 'tag': tag, 'A': A, 'C_dig': C_dig, 'curve': curve, 'seconds': time.time() - t0}
    json.dump(res, open(done, 'w'), indent=1); print(f'FINISHED {name}: digital {A:.2f}%  ->  C_dig {C_dig:.2f}%  ({res["seconds"]/60:.1f} min)')
    del analog, opt; torch.cuda.empty_cache(); return res

rows = []
for ds, jobs in (('cifar100', [(0.10, 2000, 'toolkit'), (0.07, 400, 'band'), (0.15, 400, 'high')]), ('cifar10', [(0.15, 400, 'high')])):
    data = load_cifar(ds); xtr, ytr, xte, yte = data; p1 = json.load(open(f'{OUT}/vgg8_{ds}_R.json')); nm = p1['norm']; A = p1['A']
    print(f'\n=== VGG-8 / {ds}: A {A:.2f}%, R curve', {k: round(v['mean'], 2) for k, v in p1['curve'].items()}, '===')
    for sigma_w, steps, tag in jobs: rows.append(run_long(ds, sigma_w, steps, tag, data, nm, A))
json.dump(rows, open(f'{OUT}/step29b_summary.json', 'w'), indent=1)
print('\n==== step29b summary ====')
for r in rows: print(f'{r["name"]:40s} A {r["A"]:.2f}  C_dig {r["C_dig"]:.2f}  headroom lost {(r["A"] - r["C_dig"]) / (r["A"] - (10 if r["dataset"] == "cifar10" else 1)):.2f}')
