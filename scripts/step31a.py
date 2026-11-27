# =====================================================================
# step31a: seed replication of the single-seed denoiser comparisons (referee: "single seed")
#   Two new training seeds (1, 2) for
#     safe-dose runs : KAIR DnCNN-25 @0.04, DnCNN-15 @0.028, DnCNN-50 @0.044, scratch-tight @0.07 (if its checkpoint is found)
#     clipping runs  : DnCNN-25 clip 2.5 @0.10, DnCNN-15 clip 2.5 @0.10
#   Same recipe as Series II: AnalogAdam lr 1e-4, batch 8, 64x64 BSDS500 crops, 400 steps, PCMLike g_max 25,
#   ADD_NORMAL rel_to_actual_wmax, digital bias; read-back every 50 steps on Set12 (clamped PSNR, rho, logged loss).
#   Resumable: one JSON per run on Drive; re-running skips finished runs.
# Approximate run time: T4 about 60-75 min for 12 runs (L4 about 35 min). Safe to interrupt and rerun.
# =====================================================================
import os, json, glob, math, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

ROOT = '/content/drive/MyDrive/Paper5_DNN_Neurosim'
OUT = f'{ROOT}/results/paper7_step31'; os.makedirs(OUT, exist_ok=True)
DEV = 'cuda'; STEPS = 400; LR, BATCH, CROP = 1e-4, 8, 64; SEEDS = (1, 2)
READ_AT = [1] + list(range(50, 401, 50))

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

def kair_ckpt(sigma):
    c = [p for p in sorted(glob.glob(f'{ROOT}/weights/*ncnn*{sigma}*.pth')) if 'resnet' not in p.lower()]
    assert c, (sigma, os.listdir(f'{ROOT}/weights')); return c[0]
def tight_ckpt():
    c = [p for p in glob.glob(f'{ROOT}/**/*.pth', recursive=True) if 'tight' in os.path.basename(p).lower() or 'step11' in p.lower()]
    c = [p for p in c if 'resnet' not in p.lower() and 'vgg' not in p.lower()]
    return c[0] if c else None
def load_digital(path):
    m = DnCNN(); sd = torch.load(path, map_location='cpu', weights_only=False)
    for key in ('params', 'state_dict', 'model'):
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict): sd = sd[key]
    m.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()}); return m.to(DEV).eval()
def convs(m): return [(n, l) for n, l in m.named_modules() if isinstance(l, nn.Conv2d)]
def wmax_max(m): return max(float(l.weight.detach().abs().max()) for _, l in convs(m))
@torch.no_grad()
def clip_digital(m, alpha):
    if alpha is None: return m
    for _, l in convs(m):
        s = float(l.weight.std()); l.weight.clamp_(-alpha * s, alpha * s)
    return m

def psnr(a, b):
    a = np.clip(np.rint(a * 255), 0, 255); b = np.clip(np.rint(b * 255), 0, 255)
    mse = np.mean((a - b) ** 2); return 99.0 if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)
def set12_noisy(sigma, seed=0):
    rng = np.random.default_rng(seed)
    return [(c, c + rng.standard_normal(c.shape).astype(np.float32) * sigma / 255.0) for c in set12]
@torch.no_grad()
def evaluate(model, pairs, sigma):
    ps, mses, res_e = [], [], []
    for clean, noisy in pairs:
        x = torch.from_numpy(noisy)[None, None].to(DEV); y = model(x); r = x - y
        ps.append(psnr(y[0, 0].clamp(0, 1).cpu().numpy(), clean))
        mses.append(float(((y[0, 0].clamp(0, 1) - torch.from_numpy(clean).to(DEV)) ** 2).mean())); res_e.append(float((r ** 2).mean()))
    return float(np.mean(ps)), float(np.mean(mses)), math.sqrt(np.mean(res_e)) / (sigma / 255.0)

from aihwkit.nn.conversion import convert_to_analog
from aihwkit.simulator.configs import TorchInferenceRPUConfig, WeightModifierType, WeightClipType, WeightRemapType
from aihwkit.inference import PCMLikeNoiseModel
from aihwkit.optim import AnalogAdam

def make_analog(digital, sigma_w, alpha):
    rpu = TorchInferenceRPUConfig()
    rpu.noise_model = PCMLikeNoiseModel(g_max=25.0); rpu.mapping.digital_bias = True
    rpu.modifier.type = WeightModifierType.ADD_NORMAL; rpu.modifier.std_dev = sigma_w; rpu.modifier.rel_to_actual_wmax = True
    if alpha is not None:
        rpu.clip.type = WeightClipType.LAYER_GAUSSIAN; rpu.clip.sigma = alpha
        rpu.remap.type = WeightRemapType.LAYERWISE_SYMMETRIC
    return convert_to_analog(digital, rpu).to(DEV)

@torch.no_grad()
def read_back(analog, template):
    dig = DnCNN().to(DEV).eval(); dig.load_state_dict(template.state_dict())
    for name, mod in convs(dig):
        res = analog.get_submodule(name).get_weights()
        w = res[0] if isinstance(res, (tuple, list)) else res
        b = res[1] if isinstance(res, (tuple, list)) and len(res) > 1 else None
        mod.weight.copy_(w.reshape(mod.weight.shape).to(DEV))
        if b is not None: mod.bias.copy_(b.reshape(mod.bias.shape).to(DEV))
    return dig

def batch_crops(rng, sigma):
    xs = []
    for _ in range(BATCH):
        im = train_imgs[rng.integers(len(train_imgs))]; H, W = im.shape
        i = rng.integers(0, H - CROP + 1); j = rng.integers(0, W - CROP + 1); c = im[i:i + CROP, j:j + CROP]
        if rng.random() < 0.5: c = c[:, ::-1]
        xs.append(np.ascontiguousarray(c))
    clean = torch.from_numpy(np.stack(xs))[:, None].to(DEV)
    return clean, clean + torch.randn_like(clean) * sigma / 255.0

def run_one(tag, path, sigma, alpha, sigma_w, seed):
    name = f'{tag}_clip{alpha}_s{sigma_w:.3f}_seed{seed}'; done = f'{OUT}/{name}.json'
    if os.path.exists(done): print('done already:', name); return
    pairs = set12_noisy(sigma); floor = 20 * math.log10(255.0 / sigma); triv = (sigma / 255.0) ** 2
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    template = clip_digital(load_digital(path), alpha); A = evaluate(template, pairs, sigma)[0]
    analog = make_analog(clip_digital(load_digital(path), alpha), sigma_w, alpha)
    opt = AnalogAdam(analog.parameters(), lr=LR); opt.regroup_param_groups(analog)
    t0 = time.time(); curve = []; analog.train(); min_c = 99.0
    for step in range(1, STEPS + 1):
        clean, noisy = batch_crops(rng, sigma)
        opt.zero_grad(); loss = F.mse_loss(analog(noisy), clean); loss.backward(); opt.step()
        if step in READ_AT:
            analog.eval(); dig = read_back(analog, template); p, mse, rho = evaluate(dig, pairs, sigma); analog.train(); min_c = min(min_c, p)
            curve.append({'step': step, 'C_dig': p, 'rho': rho, 'loss': float(loss), 'loss_over_Ltriv': float(loss) / triv, 'wmax': wmax_max(dig)})
            print(f'  {name} step {step:4d}  C_dig {p:6.2f}  rho {rho:.4f}  loss/Ltriv {float(loss)/triv:.3f}', flush=True)
    res = {'name': name, 'tag': tag, 'ckpt': os.path.relpath(path, ROOT), 'sigma': sigma, 'alpha': alpha, 'sigma_w': sigma_w, 'seed': seed,
           'A': A, 'floor': floor, 'C_dig': curve[-1]['C_dig'], 'rho_Cdig': curve[-1]['rho'], 'min_Cdig': min_c,
           'headroom_lost': (A - curve[-1]['C_dig']) / (A - floor), 'curve': curve, 'seconds': time.time() - t0}
    json.dump(res, open(done, 'w'), indent=1)
    print(f'FINISHED {name}: A {A:.2f} -> C_dig {res["C_dig"]:.2f} dB (floor {floor:.2f}), lost {res["headroom_lost"]:.2f}, rho {res["rho_Cdig"]:.3f}  ({res["seconds"]/60:.1f} min)', flush=True)
    del analog, opt; torch.cuda.empty_cache()

JOBS = [('DnCNN25', kair_ckpt(25), 25, None, 0.040), ('DnCNN15', kair_ckpt(15), 15, None, 0.028), ('DnCNN50', kair_ckpt(50), 50, None, 0.044),
        ('DnCNN25', kair_ckpt(25), 25, 2.5, 0.100), ('DnCNN15', kair_ckpt(15), 15, 2.5, 0.100)]
tp = tight_ckpt()
if tp: JOBS.insert(3, ('tight', tp, 25, None, 0.070)); print('scratch-tight checkpoint:', tp)
else: print('scratch-tight checkpoint not found under', ROOT, '-> skipped (report this)')
for seed in SEEDS:
    for tag, path, sigma, alpha, d in JOBS: run_one(tag, path, sigma, alpha, d, seed)

rows = [json.load(open(f)) for f in sorted(glob.glob(f'{OUT}/*_clip*_seed*.json'))]
print('\n==== step31a summary (new seeds) ====')
print(f'{"run":36s} {"A":>7s} {"C_dig":>7s} {"lost":>6s} {"rho":>6s} {"minC":>7s}')
for r in rows: print(f'{r["name"]:36s} {r["A"]:7.2f} {r["C_dig"]:7.2f} {r["headroom_lost"]:6.2f} {r["rho_Cdig"]:6.3f} {r["min_Cdig"]:7.2f}')
json.dump(rows, open(f'{OUT}/step31a_summary.json', 'w'), indent=1); print('saved', f'{OUT}/step31a_summary.json')
