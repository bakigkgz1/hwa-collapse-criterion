# =====================================================================
# step31b: seed replication of the single-seed classifier comparisons (referee: "single seed")
#   ResNet-18 CIFAR-10 / CIFAR-100, same recipe as Series II (AnalogAdam lr 1e-4, 400 steps), two new seeds (1, 2):
#     safe-dose runs, BN adapting, batch 8 : CIFAR-10 @0.135, CIFAR-100 @0.130
#     frozen-BN controls, batch 8          : CIFAR-10 @0.10, CIFAR-100 @0.10, CIFAR-100 @0.13
#   Digital read-back on the full test set at the end, 2000-image probe every 50 steps, logged loss.
#   Also prints the key/shape listing of weights/vgg8_cifar10.pth (needed to write the VGG-8 repeat, step31c).
#   Resumable: one JSON per run on Drive. Approximate run time: T4 about 40-50 min for 10 runs (L4 about 25 min).
# =====================================================================
import os, json, glob, math, time, pickle
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ROOT = '/content/drive/MyDrive/Paper5_DNN_Neurosim'
OUT = f'{ROOT}/results/paper7_step31'; os.makedirs(OUT, exist_ok=True)
DEV = 'cuda'; STEPS = 400; LR = 1e-4; SEEDS = (1, 2)
JOBS = {'cifar10': [('bntrain_b8', False, 8, 0.135), ('bnfrozen_b8', True, 8, 0.10)],
        'cifar100': [('bntrain_b8', False, 8, 0.130), ('bnfrozen_b8', True, 8, 0.10), ('bnfrozen_b8', True, 8, 0.13)]}

# ---- VGG-8 checkpoint listing (for step31c) ----
for vp in sorted(glob.glob(f'{ROOT}/weights/*vgg*.pth')):
    sd = torch.load(vp, map_location='cpu', weights_only=False)
    for key in ('state_dict', 'model', 'net', 'params', 'model_state_dict'):
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict): sd = sd[key]
    print('VGG checkpoint', os.path.basename(vp), 'extra keys:', [k for k in sd if not torch.is_tensor(sd[k])] if isinstance(sd, dict) else type(sd))
    if isinstance(sd, dict):
        for k, v in sd.items():
            if torch.is_tensor(v): print('   ', k, tuple(v.shape))
    break

# ---------------- model (weiaicunzai ResNet-18 for CIFAR) ----------------
class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, i, o, stride=1):
        super().__init__()
        self.residual_function = nn.Sequential(nn.Conv2d(i, o, 3, stride, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                               nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o))
        self.shortcut = nn.Sequential()
        if stride != 1 or i != o: self.shortcut = nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))
    def forward(self, x): return F.relu(self.residual_function(x) + self.shortcut(x))
class ResNet18C(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(3, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.conv2_x = nn.Sequential(BasicBlock(64, 64), BasicBlock(64, 64))
        self.conv3_x = nn.Sequential(BasicBlock(64, 128, 2), BasicBlock(128, 128))
        self.conv4_x = nn.Sequential(BasicBlock(128, 256, 2), BasicBlock(256, 256))
        self.conv5_x = nn.Sequential(BasicBlock(256, 512, 2), BasicBlock(512, 512))
        self.avg_pool = nn.AdaptiveAvgPool2d(1); self.fc = nn.Linear(512, num_classes)
    def forward(self, x):
        x = self.conv5_x(self.conv4_x(self.conv3_x(self.conv2_x(self.conv1(x)))))
        return self.fc(torch.flatten(self.avg_pool(x), 1))

CKPT = {}   # chosen per dataset by the probe below (highest clean accuracy over all candidates and normalizations)
def candidates(ds):
    tag = 'cifar100' if ds == 'cifar100' else 'cifar10'
    c = glob.glob(f'{ROOT}/weights/*.pth') + glob.glob(f'{ROOT}/results/**/*.pth', recursive=True) + glob.glob(f'{ROOT}/results/**/*.pt', recursive=True)
    c = [p for p in c if tag in os.path.basename(p).lower().replace('-', '').replace('_', '') or (ds == 'cifar100' and 'step23' in p)]
    if ds == 'cifar10': c = [p for p in c if 'cifar100' not in os.path.basename(p).lower()]
    return sorted(set(c))
def find_ckpt(ds): return CKPT[ds]
def try_load(ds, path):
    m = ResNet18C(10 if ds == 'cifar10' else 100)
    sd = torch.load(path, map_location='cpu', weights_only=False)
    for key in ('state_dict', 'model', 'net', 'params', 'model_state_dict'):
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict): sd = sd[key]
    if not isinstance(sd, dict): return None
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    try: m.load_state_dict(sd); return m.to(DEV).eval()
    except Exception as e: return None
def load_digital(ds):
    m = ResNet18C(10 if ds == 'cifar10' else 100)
    sd = torch.load(find_ckpt(ds), map_location='cpu', weights_only=False)
    for key in ('state_dict', 'model', 'net', 'params'):
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict): sd = sd[key]
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    m.load_state_dict(sd); return m.to(DEV).eval()

# ---------------- data ----------------
import tarfile, urllib.request, hashlib
def _unpickle(p):
    with open(p, 'rb') as f: return pickle.load(f, encoding='latin1')
URLS = {'cifar10': 'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz', 'cifar100': 'https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz'}
MARK = {'cifar10': 'data_batch_1', 'cifar100': 'train'}; DIRN = {'cifar10': 'cifar-10-batches-py', 'cifar100': 'cifar-100-python'}
def locate_python_batches(ds):
    """return the directory holding the python-pickle batches, extracting a tgz from Drive or downloading if needed."""
    hits = glob.glob(f'{ROOT}/data/**/{DIRN[ds]}/{MARK[ds]}', recursive=True) + glob.glob(f'/content/cifar_extract/{DIRN[ds]}/{MARK[ds]}')
    if hits: return os.path.dirname(hits[0])
    tg = [p for p in glob.glob(f'{ROOT}/data/**/*.tar.gz', recursive=True) + glob.glob(f'{ROOT}/data/**/*.tgz', recursive=True) if ('100' in os.path.basename(p)) == (ds == 'cifar100') and 'cifar' in p.lower()]
    os.makedirs('/content/cifar_extract', exist_ok=True)
    if not tg:
        dst = f'/content/{os.path.basename(URLS[ds])}'
        if not os.path.exists(dst): print('  downloading', URLS[ds], flush=True); urllib.request.urlretrieve(URLS[ds], dst)
        tg = [dst]
    print('  extracting', tg[0], flush=True)
    with tarfile.open(tg[0]) as t: t.extractall('/content/cifar_extract')
    hits = glob.glob(f'/content/cifar_extract/**/{DIRN[ds]}/{MARK[ds]}', recursive=True); assert hits, 'extraction failed'
    return os.path.dirname(hits[0])
def tensors_fallback(path):
    t = torch.load(path, map_location='cpu', weights_only=False); flat = {}
    def walk(o, pre=''):
        if isinstance(o, dict):
            for k, v in o.items(): walk(v, f'{pre}{k}.')
        elif isinstance(o, (list, tuple)):
            for i, v in enumerate(o): walk(v, f'{pre}{i}.')
        elif torch.is_tensor(o) or isinstance(o, np.ndarray): flat[pre[:-1]] = torch.as_tensor(o)
    walk(t); print('  tensor file entries:', {k: tuple(v.shape) for k, v in flat.items()})
    imgs = {k: v for k, v in flat.items() if v.dim() == 4}; labs = {k: v for k, v in flat.items() if v.dim() == 1}
    ks = sorted(imgs, key=lambda k: imgs[k].shape[0]); xte, xtr = imgs[ks[0]], imgs[ks[-1]]
    ytr = [v for v in labs.values() if v.shape[0] == xtr.shape[0]][0]; yte = [v for v in labs.values() if v.shape[0] == xte.shape[0]][0]
    def to_nchw(x):
        x = x.float(); x = x.permute(0, 3, 1, 2) if x.shape[-1] == 3 else x
        return (x * 255).numpy() if float(x.max()) <= 1.0 else x.numpy()
    return to_nchw(xtr), ytr.numpy(), to_nchw(xte), yte.numpy()
def load_cifar(ds):
    try:
        d = locate_python_batches(ds); print('  batches at', d)
        if ds == 'cifar10':
            tr = [_unpickle(f'{d}/data_batch_{i}') for i in range(1, 6)]; te = _unpickle(f'{d}/test_batch')
            xtr = np.concatenate([b['data'] for b in tr]).reshape(-1, 3, 32, 32); ytr = np.concatenate([b['labels'] for b in tr])
            xte = te['data'].reshape(-1, 3, 32, 32); yte = np.array(te['labels'])
        else:
            tr = _unpickle(f'{d}/train'); te = _unpickle(f'{d}/test')
            xtr = tr['data'].reshape(-1, 3, 32, 32); ytr = np.array(tr['fine_labels']); xte = te['data'].reshape(-1, 3, 32, 32); yte = np.array(te['fine_labels'])
    except Exception as e:
        print('  pickle route failed:', repr(e))
        pts = [p for p in glob.glob(f'{ROOT}/data/**/*.pt', recursive=True) if ('100' in os.path.basename(p)) == (ds == 'cifar100') and 'cifar' in os.path.basename(p).lower()]
        assert pts, f'no CIFAR source found for {ds}; data dir: {os.listdir(f"{ROOT}/data")}'
        print('  using tensor file', pts[0]); xtr, ytr, xte, yte = tensors_fallback(pts[0])
    return xtr.astype(np.float32) / 255.0, ytr.astype(np.int64), xte.astype(np.float32) / 255.0, yte.astype(np.int64)

# the checkpoints were trained with inputs scaled to [-1, 1]: (x - 0.5) / 0.5  (probe of 27 Nov: 94.3% / 78.4% on 2000 test images)
NORMS = {'half': ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))}
PREFERRED = {'cifar10': 'weights/resnet18_cifar10_seed5678.pth', 'cifar100': 'weights/resnet18_cifar100_primary.pth'}
def normalize(x, nm):
    m, s = NORMS[nm]; m = torch.tensor(m, device=x.device).view(1, 3, 1, 1); s = torch.tensor(s, device=x.device).view(1, 3, 1, 1)
    return (x - m) / s

@torch.no_grad()
def accuracy(model, xte, yte, nm, n=None):
    model.eval(); correct = 0; N = len(xte) if n is None else n
    for i in range(0, N, 500):
        xb = normalize(torch.from_numpy(xte[i:i + 500]).to(DEV), nm); correct += int((model(xb).argmax(1).cpu().numpy() == yte[i:i + 500]).sum())
    return 100.0 * correct / N

def pick_ckpt_and_norm(ds, xte, yte):
    pref = f'{ROOT}/{PREFERRED[ds]}'
    if os.path.exists(pref) and try_load(ds, pref) is not None: CKPT[ds] = pref; return 'half'
    best = None
    for path in candidates(ds):
        model = try_load(ds, path)
        if model is None: continue
        a = accuracy(model, xte, yte, 'half', n=2000); print(f'  {os.path.relpath(path, ROOT):55s} {a:6.2f}% (2000 test images)')
        if best is None or a > best[1]: best = (path, a)
        del model; torch.cuda.empty_cache()
    assert best is not None, f'no loadable checkpoint for {ds}'
    CKPT[ds] = best[0]; return 'half'

def augment(x):
    # random crop with 4-pixel padding + horizontal flip, as in the training recipe of the checkpoints
    B = x.shape[0]; xp = F.pad(x, (4, 4, 4, 4), mode='reflect'); out = torch.empty_like(x)
    for b in range(B):
        i, j = np.random.randint(0, 9, 2); out[b] = xp[b, :, i:i + 32, j:j + 32]
    flip = torch.rand(B, device=x.device) < 0.5; out[flip] = out[flip].flip(-1); return out

# ---------------- AIHWKit ----------------
from aihwkit.nn.conversion import convert_to_analog
from aihwkit.simulator.configs import TorchInferenceRPUConfig, WeightModifierType
from aihwkit.inference import PCMLikeNoiseModel
from aihwkit.optim import AnalogAdam

def make_analog(digital, sigma_w):
    rpu = TorchInferenceRPUConfig(); rpu.noise_model = PCMLikeNoiseModel(g_max=25.0); rpu.mapping.digital_bias = True
    if sigma_w > 0:
        rpu.modifier.type = WeightModifierType.ADD_NORMAL; rpu.modifier.std_dev = sigma_w; rpu.modifier.rel_to_actual_wmax = True
    return convert_to_analog(digital, rpu).to(DEV)

@torch.no_grad()
def read_back(analog, ds):
    dig = ResNet18C(10 if ds == 'cifar10' else 100).to(DEV)
    for name, mod in dig.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            res = analog.get_submodule(name).get_weights()
            w = res[0] if isinstance(res, (tuple, list)) else res; b = res[1] if isinstance(res, (tuple, list)) and len(res) > 1 else None
            mod.weight.copy_(w.reshape(mod.weight.shape).to(DEV))
            if b is not None and mod.bias is not None: mod.bias.copy_(b.reshape(mod.bias.shape).to(DEV))
        elif isinstance(mod, nn.BatchNorm2d):
            mod.load_state_dict(analog.get_submodule(name).state_dict())
    return dig.eval()

def set_mode(analog, bn_frozen):
    analog.train()
    if bn_frozen:
        for m in analog.modules():
            if isinstance(m, nn.BatchNorm2d): m.eval()

def run_one(ds, arm, bn_frozen, batch, sigma_w, data, nm, A, seed):
    name = f'{ds}_{arm}_s{sigma_w:.3f}_seed{seed}'; done = f'{OUT}/{name}.json'
    if os.path.exists(done): print('done already:', name); return
    xtr, ytr, xte, yte = data
    torch.manual_seed(seed); np.random.seed(seed)
    analog = make_analog(load_digital(ds), sigma_w)
    opt = AnalogAdam(analog.parameters(), lr=LR); opt.regroup_param_groups(analog)
    t0 = time.time(); curve = []; set_mode(analog, bn_frozen)
    for step in range(1, STEPS + 1):
        idx = np.random.randint(0, len(xtr), batch)
        xb = augment(torch.from_numpy(xtr[idx]).to(DEV)); yb = torch.from_numpy(ytr[idx]).to(DEV)
        opt.zero_grad(); loss = F.cross_entropy(analog(normalize(xb, nm)), yb); loss.backward(); opt.step()
        if step % 50 == 0:
            acc = accuracy(read_back(analog, ds), xte, yte, nm, n=2000); set_mode(analog, bn_frozen)
            curve.append({'step': step, 'acc2000': acc, 'loss': float(loss)})
            print(f'  {name} step {step:4d}  acc(2000) {acc:6.2f}  loss {float(loss):.4f}', flush=True)
    C_dig = accuracy(read_back(analog, ds), xte, yte, nm)
    res = {'name': name, 'dataset': ds, 'arm': arm, 'bn_frozen': bn_frozen, 'batch': batch, 'sigma_w': sigma_w, 'seed': seed, 'A': A, 'C_dig': C_dig, 'lnK': math.log(10 if ds == 'cifar10' else 100), 'lost_of_headroom': (A - C_dig) / (A - (10.0 if ds == 'cifar10' else 1.0)),
           'curve': curve, 'seconds': time.time() - t0}
    json.dump(res, open(done, 'w'), indent=1)
    print(f'FINISHED {name}: digital {A:.2f}%  ->  C_dig {C_dig:.2f}%  ({res["seconds"]/60:.1f} min)')
    del analog, opt; torch.cuda.empty_cache()


for ds in ('cifar10', 'cifar100'):
    print(f'\n=== {ds} ===')
    data = load_cifar(ds); xtr, ytr, xte, yte = data; print('  train', xtr.shape, 'test', xte.shape)
    nm = pick_ckpt_and_norm(ds, xte, yte); model = load_digital(ds); A = accuracy(model, xte, yte, nm)
    print(f'  CHOSEN checkpoint {find_ckpt(ds)}  digital accuracy {A:.2f}% (normalization {nm})'); del model
    assert A > 93 if ds == 'cifar10' else A > 76, f'digital accuracy {A:.2f}% is below the paper ceiling; stop and report'
    for seed in SEEDS:
        for arm, bn_frozen, batch, d in JOBS[ds]: run_one(ds, arm, bn_frozen, batch, d, data, nm, A, seed)

rows = [json.load(open(f)) for f in sorted(glob.glob(f'{OUT}/cifar*_seed*.json'))]
print('\n==== step31b summary (new seeds) ====')
print(f'{"run":40s} {"digital":>8s} {"C_dig":>7s} {"delta":>7s} {"loss":>7s}')
for r in rows: print(f'{r["name"]:40s} {r["A"]:8.2f} {r["C_dig"]:7.2f} {r["C_dig"]-r["A"]:+7.2f} {r["curve"][-1]["loss"]:7.3f}')
json.dump(rows, open(f'{OUT}/step31b_summary.json', 'w'), indent=1); print('saved', f'{OUT}/step31b_summary.json')
