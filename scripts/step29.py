# =====================================================================
# step29: third architecture family, VGG-8 (plain CNN, no batch normalization), CIFAR-10 / CIFAR-100
#   Part 1: digital accuracy (preprocessing chosen by probe), 20-draw R dose curve on 1000 test images,
#           sigma_safe by log-linear interpolation of R = 1.
#   Part 2: 400-step HWA (AnalogAdam lr 1e-4, batch 8) at sigma_w = 0 (control), 0.10 and the grid dose
#           nearest sigma_safe; digital read-back on the full test set. Resumable per run.
# Approximate run time on an L4: 20 min (T4: 35 min).
# =====================================================================
import os, json, glob, math, time, pickle, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT = '/content/drive/MyDrive/Paper5_DNN_Neurosim'; OUT = f'{ROOT}/results/paper7_step29'; os.makedirs(OUT, exist_ok=True)
DEV = 'cuda'; STEPS = 400; LR, BATCH = 1e-4, 8; N_DRAWS = 20
DOSE_GRID = [0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20]
CKPT = {'cifar10': 'weights/vgg8_cifar10.pth', 'cifar100': 'weights/vgg8_cifar100_seed13.pth'}

class VGG8(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(3, 128, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
                                    nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
                                    nn.Conv2d(256, 512, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.classifier = nn.Sequential(nn.Linear(8192, 1024), nn.ReLU(inplace=True), nn.Linear(1024, num_classes))
    def forward(self, x): return self.classifier(torch.flatten(self.layers(x), 1))

def load_digital(ds):
    sd = torch.load(f'{ROOT}/{CKPT[ds]}', map_location='cpu', weights_only=False)
    for k in ('state_dict', 'model', 'net', 'params'):
        if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict): sd = sd[k]
    sd = {k.replace('module.', ''): v for k, v in sd.items() if torch.is_tensor(v)}
    m = VGG8(10 if ds == 'cifar10' else 100); m.load_state_dict(sd); return m.to(DEV).eval()

def _unp(p):
    with open(p, 'rb') as f: return pickle.load(f, encoding='latin1')
def load_cifar(ds):
    if ds == 'cifar10':
        d = os.path.dirname(glob.glob(f'{ROOT}/data/**/cifar-10-batches-py/test_batch', recursive=True)[0])
        tr = [_unp(f'{d}/data_batch_{i}') for i in range(1, 6)]; te = _unp(f'{d}/test_batch')
        xtr = np.concatenate([b['data'] for b in tr]).reshape(-1, 3, 32, 32); ytr = np.concatenate([b['labels'] for b in tr]); xte = te['data'].reshape(-1, 3, 32, 32); yte = np.array(te['labels'])
    else:
        d = os.path.dirname(glob.glob(f'{ROOT}/data/**/cifar-100-python/test', recursive=True)[0])
        tr = _unp(f'{d}/train'); te = _unp(f'{d}/test')
        xtr = tr['data'].reshape(-1, 3, 32, 32); ytr = np.array(tr['fine_labels']); xte = te['data'].reshape(-1, 3, 32, 32); yte = np.array(te['fine_labels'])
    return xtr.astype(np.float32) / 255, ytr.astype(np.int64), xte.astype(np.float32) / 255, yte.astype(np.int64)

NORMS = {'half': ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)), 'c10': ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)), 'c100': ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)), 'none': ((0, 0, 0), (1, 1, 1))}
def normalize(x, nm):
    m, s = NORMS[nm]; return (x - torch.tensor(m, device=x.device).view(1, 3, 1, 1)) / torch.tensor(s, device=x.device).view(1, 3, 1, 1)
@torch.no_grad()
def accuracy(model, xte, yte, nm, n=None):
    model.eval(); c = 0; N = len(xte) if n is None else n
    for i in range(0, N, 500): c += int((model(normalize(torch.from_numpy(xte[i:i + 500]).to(DEV), nm)).argmax(1).cpu().numpy() == yte[i:i + 500]).sum())
    return 100.0 * c / N
@torch.no_grad()
def ce_loss(model, xte, yte, nm, n=1000):
    model.eval(); tot = 0.0
    for i in range(0, n, 500):
        xb = normalize(torch.from_numpy(xte[i:i + 500]).to(DEV), nm); tot += float(F.cross_entropy(model(xb), torch.from_numpy(yte[i:i + 500]).to(DEV), reduction='sum'))
    return tot / n
def augment(x):
    B = x.shape[0]; xp = F.pad(x, (4, 4, 4, 4), mode='reflect'); out = torch.empty_like(x)
    for b in range(B):
        i, j = np.random.randint(0, 9, 2); out[b] = xp[b, :, i:i + 32, j:j + 32]
    flip = torch.rand(B, device=x.device) < 0.5; out[flip] = out[flip].flip(-1); return out

def layers_of(m): return [(n, l) for n, l in m.named_modules() if isinstance(l, (nn.Conv2d, nn.Linear))]
@torch.no_grad()
def R_curve(model, xte, yte, nm, K):
    triv = math.log(K); base = {n: l.weight.detach().clone() for n, l in layers_of(model)}; wm = {n: float(w.abs().max()) for n, w in base.items()}
    out = {}
    for d in DOSE_GRID:
        v = []
        for k in range(N_DRAWS):
            g = torch.Generator(device=DEV).manual_seed(5000 + k)
            for n, l in layers_of(model): l.weight.copy_(base[n] + torch.randn(base[n].shape, generator=g, device=DEV) * d * wm[n])
            v.append(ce_loss(model, xte, yte, nm) / triv)
        for n, l in layers_of(model): l.weight.copy_(base[n])
        v = np.array(v); out[f'{d:.2f}'] = {'mean': float(v.mean()), 'median': float(np.median(v)), 'std': float(v.std(ddof=1))}
        print(f'  sigma_w={d:.2f}  R={v.mean():.3f} (median {np.median(v):.3f}, std {v.std(ddof=1):.3f})', flush=True)
    return out, max(wm.values())
def dose_for_R(curve, target=1.0):
    pts = sorted((float(k), v['mean']) for k, v in curve.items())
    for (d0, r0), (d1, r1) in zip(pts[:-1], pts[1:]):
        if r0 <= target <= r1: t = (math.log(target) - math.log(r0)) / (math.log(r1) - math.log(r0)); return float(math.exp(math.log(d0) + t * (math.log(d1) - math.log(d0))))
    return None

from aihwkit.nn.conversion import convert_to_analog
from aihwkit.simulator.configs import TorchInferenceRPUConfig, WeightModifierType
from aihwkit.inference import PCMLikeNoiseModel
from aihwkit.optim import AnalogAdam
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

def run_one(ds, sigma_w, tag, data, nm, A):
    name = f'vgg8_{ds}_{tag}_s{sigma_w:.3f}'; done = f'{OUT}/{name}.json'
    if os.path.exists(done): print('done already:', name); return json.load(open(done))
    xtr, ytr, xte, yte = data; torch.manual_seed(0); np.random.seed(0)
    analog = make_analog(load_digital(ds), sigma_w); opt = AnalogAdam(analog.parameters(), lr=LR); opt.regroup_param_groups(analog)
    t0 = time.time(); analog.train(); curve = []
    for step in range(1, STEPS + 1):
        idx = np.random.randint(0, len(xtr), BATCH); xb = augment(torch.from_numpy(xtr[idx]).to(DEV)); yb = torch.from_numpy(ytr[idx]).to(DEV)
        opt.zero_grad(); loss = F.cross_entropy(analog(normalize(xb, nm)), yb); loss.backward(); opt.step()
        if step in (50, 100, 200, 300, 400):
            acc = accuracy(read_back(analog, ds), xte, yte, nm, n=2000); analog.train(); curve.append({'step': step, 'acc2000': acc, 'loss': float(loss)})
            print(f'  {name} step {step:4d}  acc(2000) {acc:6.2f}  loss {float(loss):.4f}', flush=True)
    C_dig = accuracy(read_back(analog, ds), xte, yte, nm)
    res = {'name': name, 'dataset': ds, 'sigma_w': sigma_w, 'tag': tag, 'A': A, 'C_dig': C_dig, 'curve': curve, 'seconds': time.time() - t0}
    json.dump(res, open(done, 'w'), indent=1); print(f'FINISHED {name}: digital {A:.2f}%  ->  C_dig {C_dig:.2f}%  ({res["seconds"]/60:.1f} min)')
    del analog, opt; torch.cuda.empty_cache(); return res

summary = {}
for ds in ('cifar10', 'cifar100'):
    print(f'\n=== VGG-8 / {ds} ==='); data = load_cifar(ds); xtr, ytr, xte, yte = data; model = load_digital(ds); K = 10 if ds == 'cifar10' else 100
    probe = {nm: accuracy(model, xte, yte, nm, n=2000) for nm in NORMS}; nm = max(probe, key=probe.get); print('  preprocessing probe', {k: round(v, 2) for k, v in probe.items()}, '->', nm)
    A = accuracy(model, xte, yte, nm); print(f'  digital accuracy {A:.2f}%  (w_max {max(float(l.weight.abs().max()) for _, l in layers_of(model)):.3f})')
    p1 = f'{OUT}/vgg8_{ds}_R.json'
    if os.path.exists(p1): part1 = json.load(open(p1)); print('  R curve loaded')
    else:
        curve, wmax = R_curve(model, xte, yte, nm, K); part1 = {'A': A, 'norm': nm, 'wmax': wmax, 'clean_R': ce_loss(model, xte, yte, nm) / math.log(K), 'curve': curve, 'sigma_safe': dose_for_R(curve)}; json.dump(part1, open(p1, 'w'), indent=1)
    print(f'  clean loss / trivial = {part1["clean_R"]:.3f};  sigma_safe = {part1["sigma_safe"]}'); del model; torch.cuda.empty_cache()
    runs = [run_one(ds, 0.0, 'control', data, nm, A), run_one(ds, 0.10, 'toolkit', data, nm, A)]
    if part1['sigma_safe']:
        d_safe = min(DOSE_GRID, key=lambda d: abs(math.log(d) - math.log(part1['sigma_safe']))); runs.append(run_one(ds, d_safe, 'safe', data, nm, A))
    summary[ds] = {'part1': part1, 'runs': runs}
json.dump(summary, open(f'{OUT}/step29_summary.json', 'w'), indent=1)
print('\n==== step29 summary ====')
for ds, s in summary.items():
    print(f'{ds}: A {s["part1"]["A"]:.2f}  R@0.10 {s["part1"]["curve"]["0.10"]["mean"]:.2f}  sigma_safe {s["part1"]["sigma_safe"]}')
    for r in s['runs']: print(f'   {r["tag"]:8s} sigma_w {r["sigma_w"]:.3f}  C_dig {r["C_dig"]:.2f}')
print('saved', f'{OUT}/step29_summary.json')
