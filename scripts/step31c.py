# =====================================================================
# step31c: seed replication of the VGG-8 (no batch normalization) dose runs (referee: "single seed")
#   VGG-8 CIFAR-10 @0.10, @0.15 and CIFAR-100 @0.05, 0.07, 0.10, 0.15; seeds 1 and 2; same recipe as Series II
#   (AnalogAdam lr 1e-4, batch 8, 400 steps, PCMLike g_max 25, ADD_NORMAL rel_to_actual_wmax, digital bias).
#   Digital read-back on the full test set at the end, 2000-image probe every 50 steps, logged noisy loss (vs ln K).
#   Resumable: one JSON per run on Drive. Approximate run time: T4 about 15-20 min for 12 runs.
# =====================================================================
import os, json, glob, math, time, pickle
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ROOT = '/content/drive/MyDrive/Paper5_DNN_Neurosim'
OUT = f'{ROOT}/results/paper7_step31'; os.makedirs(OUT, exist_ok=True)
DEV = 'cuda'; STEPS = 400; LR = 1e-4; BATCH = 8; SEEDS = (1, 2)
DOSES = {'cifar10': [0.10, 0.15], 'cifar100': [0.05, 0.07, 0.10, 0.15]}
CKPT = {'cifar10': f'{ROOT}/weights/vgg8_cifar10.pth', 'cifar100': f'{ROOT}/weights/vgg8_cifar100_seed13.pth'}
CEIL = {'cifar10': 90.31, 'cifar100': 69.98}

class VGG8(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(3, 128, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
                                    nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
                                    nn.Conv2d(256, 512, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.classifier = nn.Sequential(nn.Linear(8192, 1024), nn.ReLU(inplace=True), nn.Linear(1024, num_classes))
    def forward(self, x): return self.classifier(torch.flatten(self.layers(x), 1))
def load_digital(ds):
    m = VGG8(10 if ds == 'cifar10' else 100); sd = torch.load(CKPT[ds], map_location='cpu', weights_only=False)
    for key in ('state_dict', 'model', 'net', 'params', 'model_state_dict'):
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict): sd = sd[key]
    sd = {k.replace('module.', ''): v for k, v in sd.items() if torch.is_tensor(v)}
    missing, unexpected = m.load_state_dict(sd, strict=False); assert not missing, missing
    return m.to(DEV).eval()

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


def normalize(x): return (x - 0.5) / 0.5
@torch.no_grad()
def accuracy(model, xte, yte, n=None):
    model.eval(); correct = 0; N = len(xte) if n is None else n
    for i in range(0, N, 500):
        xb = normalize(torch.from_numpy(xte[i:i + 500]).to(DEV)); correct += int((model(xb).argmax(1).cpu().numpy() == yte[i:i + 500]).sum())
    return 100.0 * correct / N
def augment(x):
    B = x.shape[0]; xp = F.pad(x, (4, 4, 4, 4), mode='reflect'); out = torch.empty_like(x)
    for b in range(B):
        i, j = np.random.randint(0, 9, 2); out[b] = xp[b, :, i:i + 32, j:j + 32]
    flip = torch.rand(B, device=x.device) < 0.5; out[flip] = out[flip].flip(-1); return out

from aihwkit.nn.conversion import convert_to_analog
from aihwkit.simulator.configs import TorchInferenceRPUConfig, WeightModifierType
from aihwkit.inference import PCMLikeNoiseModel
from aihwkit.optim import AnalogAdam
def make_analog(digital, sigma_w):
    rpu = TorchInferenceRPUConfig(); rpu.noise_model = PCMLikeNoiseModel(g_max=25.0); rpu.mapping.digital_bias = True
    rpu.modifier.type = WeightModifierType.ADD_NORMAL; rpu.modifier.std_dev = sigma_w; rpu.modifier.rel_to_actual_wmax = True
    return convert_to_analog(digital, rpu).to(DEV)
@torch.no_grad()
def read_back(analog, ds):
    dig = VGG8(10 if ds == 'cifar10' else 100).to(DEV)
    for name, mod in dig.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            res = analog.get_submodule(name).get_weights()
            w = res[0] if isinstance(res, (tuple, list)) else res; b = res[1] if isinstance(res, (tuple, list)) and len(res) > 1 else None
            mod.weight.copy_(w.reshape(mod.weight.shape).to(DEV))
            if b is not None and mod.bias is not None: mod.bias.copy_(b.reshape(mod.bias.shape).to(DEV))
    return dig.eval()

def run_one(ds, sigma_w, data, A, seed):
    name = f'vgg8_{ds}_s{sigma_w:.3f}_seed{seed}'; done = f'{OUT}/{name}.json'
    if os.path.exists(done): print('done already:', name); return
    xtr, ytr, xte, yte = data; lnK = math.log(10 if ds == 'cifar10' else 100)
    torch.manual_seed(seed); np.random.seed(seed)
    analog = make_analog(load_digital(ds), sigma_w); opt = AnalogAdam(analog.parameters(), lr=LR); opt.regroup_param_groups(analog)
    t0 = time.time(); curve = []; analog.train()
    for step in range(1, STEPS + 1):
        idx = np.random.randint(0, len(xtr), BATCH)
        xb = augment(torch.from_numpy(xtr[idx]).to(DEV)); yb = torch.from_numpy(ytr[idx]).to(DEV)
        opt.zero_grad(); loss = F.cross_entropy(analog(normalize(xb)), yb); loss.backward(); opt.step()
        if step % 50 == 0:
            acc = accuracy(read_back(analog, ds), xte, yte, n=2000); analog.train()
            curve.append({'step': step, 'acc2000': acc, 'loss': float(loss), 'loss_over_lnK': float(loss) / lnK})
            print(f'  {name} step {step:4d}  acc(2000) {acc:6.2f}  loss {float(loss):.3f} (ln K {lnK:.2f})', flush=True)
    C_dig = accuracy(read_back(analog, ds), xte, yte)
    res = {'name': name, 'dataset': ds, 'sigma_w': sigma_w, 'seed': seed, 'A': A, 'C_dig': C_dig, 'lnK': lnK,
           'lost_of_headroom': (A - C_dig) / (A - (10.0 if ds == 'cifar10' else 1.0)), 'curve': curve, 'seconds': time.time() - t0}
    json.dump(res, open(done, 'w'), indent=1)
    print(f'FINISHED {name}: digital {A:.2f}%  ->  C_dig {C_dig:.2f}%  lost {res["lost_of_headroom"]:.2f}  ({res["seconds"]/60:.1f} min)', flush=True)
    del analog, opt; torch.cuda.empty_cache()

for ds in ('cifar10', 'cifar100'):
    print(f'\n=== {ds} ===')
    data = load_cifar(ds); xtr, ytr, xte, yte = data
    model = load_digital(ds); A = accuracy(model, xte, yte); del model
    print(f'  checkpoint {os.path.basename(CKPT[ds])}  digital accuracy {A:.2f}% (paper: {CEIL[ds]})')
    assert abs(A - CEIL[ds]) < 1.0, f'digital accuracy {A:.2f}% differs from the paper ceiling {CEIL[ds]}; stop and report'
    for seed in SEEDS:
        for d in DOSES[ds]: run_one(ds, d, data, A, seed)

rows = [json.load(open(f)) for f in sorted(glob.glob(f'{OUT}/vgg8_*_seed*.json'))]
print('\n==== step31c summary (new seeds) ====')
print(f'{"run":34s} {"digital":>8s} {"C_dig":>7s} {"lost":>6s} {"loss/lnK":>9s}')
for r in rows: print(f'{r["name"]:34s} {r["A"]:8.2f} {r["C_dig"]:7.2f} {r["lost_of_headroom"]:6.2f} {r["curve"][-1]["loss_over_lnK"]:9.3f}')
json.dump(rows, open(f'{OUT}/step31c_summary.json', 'w'), indent=1); print('saved', f'{OUT}/step31c_summary.json')
