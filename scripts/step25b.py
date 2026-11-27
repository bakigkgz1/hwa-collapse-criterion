# =====================================================================
# step25b: R statistics for the step25 doses (referee M2 + M8)
#   Three KAIR checkpoints (DnCNN-15, -25, -50), 20 noise draws per dose.
#   For every draw the noisy loss is computed two ways:
#     clamped   : output clipped to [0,1] before the MSE  (paper definition)
#     unclamped : raw output                              (training objective)
#   and on two image sets:
#     Set12 (reporting images)  and  512 fixed BSDS500 training crops.
#   Reports mean, median, std and the fraction of saturating draws.
# Approximate run time on an L4: 8-12 min.
# =====================================================================
import os, json, glob, math, time
import numpy as np, torch, torch.nn as nn
from PIL import Image

ROOT = '/content/drive/MyDrive/Paper5_DNN_Neurosim'
OUT = f'{ROOT}/results/paper7_step25'; os.makedirs(OUT, exist_ok=True)
DEV = 'cuda'; N_DRAWS = 20; N_CROPS = 512; CROP = 64
DOSES = {15: [0.020, 0.025, 0.0274, 0.030, 0.0329, 0.036, 0.0378, 0.040, 0.045, 0.050, 0.070, 0.100],
         25: [0.030, 0.040, 0.050, 0.060, 0.070, 0.100],
         50: [0.030, 0.040, 0.0440, 0.045, 0.050, 0.0509, 0.0551, 0.060, 0.070, 0.100]}

def find_ckpt(sigma):
    c = [p for p in sorted(glob.glob(f'{ROOT}/weights/*ncnn*{sigma}*.pth')) if 'resnet' not in p.lower()]
    assert c, (sigma, os.listdir(f'{ROOT}/weights')); return c[0]
def load_gray(p): return np.asarray(Image.open(p).convert('L'), dtype=np.float32) / 255.0
set12 = [load_gray(p) for p in sorted(glob.glob(f'{ROOT}/data/Set12/*.png')) + sorted(glob.glob(f'{ROOT}/data/Set12/*.tif'))]
train_imgs = [load_gray(p) for p in sorted(glob.glob(f'{ROOT}/data/BSDS500/train/*.jpg'))]
assert len(set12) == 12 and len(train_imgs) >= 100

class DnCNN(nn.Module):
    def __init__(self, nb=17, nc=64):
        super().__init__()
        L = [nn.Conv2d(1, nc, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(nb - 2): L += [nn.Conv2d(nc, nc, 3, padding=1), nn.ReLU(inplace=True)]
        L += [nn.Conv2d(nc, 1, 3, padding=1)]
        self.model = nn.Sequential(*L)
    def forward(self, x): return x - self.model(x)
def load_digital(path):
    m = DnCNN(); sd = torch.load(path, map_location='cpu')
    if 'params' in sd: sd = sd['params']
    m.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()}); return m.to(DEV).eval()

def make_sets(sigma):
    rng = np.random.default_rng(0)
    s12 = [(torch.from_numpy(c)[None, None].to(DEV), torch.from_numpy(c + rng.standard_normal(c.shape).astype(np.float32) * sigma / 255).to(DEV)[None, None]) for c in set12]
    rng = np.random.default_rng(123); xs = []
    for _ in range(N_CROPS):
        im = train_imgs[rng.integers(len(train_imgs))]; H, W = im.shape
        i = rng.integers(0, H - CROP + 1); j = rng.integers(0, W - CROP + 1); xs.append(im[i:i + CROP, j:j + CROP])
    clean = torch.from_numpy(np.stack(xs))[:, None].to(DEV)
    noisy = clean + torch.from_numpy(rng.standard_normal(clean.shape).astype(np.float32)).to(DEV) * sigma / 255
    crops = [(clean[k:k + 64], noisy[k:k + 64]) for k in range(0, N_CROPS, 64)]
    return s12, crops

@torch.no_grad()
def losses(model, pairs):
    lc, lu, n = 0.0, 0.0, 0
    for clean, noisy in pairs:
        y = model(noisy); k = clean.numel()
        lu += float(((y - clean) ** 2).sum()); lc += float(((y.clamp(0, 1) - clean) ** 2).sum()); n += k
    return lc / n, lu / n

@torch.no_grad()
def draws(model, dose, s12, crops):
    base = {nme: m.weight.detach().clone() for nme, m in model.named_modules() if isinstance(m, nn.Conv2d)}
    wm = {nme: float(w.abs().max()) for nme, w in base.items()}
    rows = []
    for k in range(N_DRAWS):
        g = torch.Generator(device=DEV).manual_seed(5000 + k)
        for nme, m in model.named_modules():
            if isinstance(m, nn.Conv2d): m.weight.copy_(base[nme] + torch.randn(base[nme].shape, generator=g, device=DEV) * dose * wm[nme])
        a = losses(model, s12); b = losses(model, crops); rows.append(a + b)
    for nme, m in model.named_modules():
        if isinstance(m, nn.Conv2d): m.weight.copy_(base[nme])
    return np.array(rows)   # columns: set12_clamped, set12_raw, train_clamped, train_raw

def stats(v):
    return {'mean': float(v.mean()), 'median': float(np.median(v)), 'std': float(v.std(ddof=1)), 'min': float(v.min()), 'max': float(v.max())}

out = {}
t0 = time.time()
for sigma in (15, 25, 50):
    model = load_digital(find_ckpt(sigma)); s12, crops = make_sets(sigma); triv = (sigma / 255) ** 2
    cl = losses(model, s12); ct = losses(model, crops)
    out[str(sigma)] = {'trivial': triv, 'clean_loss_set12': cl[0], 'clean_loss_train': ct[0], 'doses': {}}
    print(f'\n=== DnCNN-{sigma}  (clean loss / trivial: Set12 {cl[0]/triv:.3f}, train crops {ct[0]/triv:.3f}) ===')
    print(f'{"dose":>7s} | {"Set12 clamped R":^28s} | {"Set12 raw R":^20s} | {"train clamped R":^20s} | sat.frac')
    print(f'{"":>7s} | {"mean":>8s} {"median":>8s} {"std":>8s} | {"mean":>8s} {"median":>8s} | {"mean":>8s} {"median":>8s} |')
    for d in DOSES[sigma]:
        r = draws(model, d, s12, crops) / triv
        sat = float(np.mean(r[:, 0] > 0.5 * r[:, 0].max())) if r[:, 0].max() > 5 else 0.0
        rec = {'set12_clamped': stats(r[:, 0]), 'set12_raw': stats(r[:, 1]), 'train_clamped': stats(r[:, 2]), 'train_raw': stats(r[:, 3]),
               'draws_set12_clamped': r[:, 0].tolist(), 'draws_set12_raw': r[:, 1].tolist(), 'draws_train_clamped': r[:, 2].tolist()}
        out[str(sigma)]['doses'][f'{d:.4f}'] = rec
        a, b, c = rec['set12_clamped'], rec['set12_raw'], rec['train_clamped']
        print(f'{d:7.4f} | {a["mean"]:8.3f} {a["median"]:8.3f} {a["std"]:8.3f} | {b["mean"]:8.2f} {b["median"]:8.2f} | {c["mean"]:8.3f} {c["median"]:8.3f} | {sat:.2f}', flush=True)
    del model; torch.cuda.empty_cache()
json.dump(out, open(f'{OUT}/step25b_R_stats.json', 'w'), indent=1)
print(f'\nsaved {OUT}/step25b_R_stats.json  ({(time.time()-t0)/60:.1f} min)')
