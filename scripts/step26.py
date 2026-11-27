# =====================================================================
# step26: does Rasch-style weight clipping / remapping change the verdict? (referee M5)
#   Nets: KAIR DnCNN-25 (the collapsing checkpoint) and DnCNN-15.
#   Clipping: LAYER_GAUSSIAN at alpha * std per layer (Rasch et al. default alpha 2.5,
#             plus a gentler 4.0) and no clipping; remap LAYERWISE_SYMMETRIC with clipping.
#   Part 1 (pure torch): clip the digital weights once -> digital PSNR, new w_max,
#             and R (clamped, 20 draws) at the toolkit dose and at a mid dose.
#   Part 2 (AIHWKit): 400-step HWA with clip+remap active, digital read-back,
#             C_dig and rho at the end, w_max along the run (to confirm the clip acts).
#   Resumable per run (JSON per run on Drive).
# Approximate run time on an L4: 30-40 min.
# =====================================================================
import os, json, glob, math, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

ROOT = '/content/drive/MyDrive/Paper5_DNN_Neurosim'
OUT = f'{ROOT}/results/paper7_step26'; os.makedirs(OUT, exist_ok=True)
DEV = 'cuda'; N_DRAWS = 20; STEPS = 400; LR, BATCH, CROP = 1e-4, 8, 64
NETS = (25, 15)
ALPHAS = (2.5, 4.0, None)                       # None = no clipping (reference recipe)
DOSES = {25: (0.10, 0.05), 15: (0.10, 0.03)}
READ_AT = [1, 50, 100, 200, 300, 400]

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
    m = DnCNN(); sd = torch.load(path, map_location='cpu', weights_only=True)
    if 'params' in sd: sd = sd['params']
    m.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()}); return m.to(DEV).eval()
def convs(m): return [(n, l) for n, l in m.named_modules() if isinstance(l, nn.Conv2d)]
def wmax_max(m): return max(float(l.weight.detach().abs().max()) for _, l in convs(m))

@torch.no_grad()
def clip_digital(m, alpha):
    """Rasch-style layer-Gaussian clip: |w| <= alpha * std(w) per layer."""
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
        out = y[0, 0].clamp(0, 1).cpu().numpy(); ps.append(psnr(out, clean))
        mses.append(float(((y[0, 0].clamp(0, 1) - torch.from_numpy(clean).to(DEV)) ** 2).mean())); res_e.append(float((r ** 2).mean()))
    return float(np.mean(ps)), float(np.mean(mses)), math.sqrt(np.mean(res_e)) / (sigma / 255.0)

@torch.no_grad()
def R_stats(model, dose, pairs, sigma):
    triv = (sigma / 255.0) ** 2
    base = {n: l.weight.detach().clone() for n, l in convs(model)}; wm = {n: float(w.abs().max()) for n, w in base.items()}
    vals = []
    for k in range(N_DRAWS):
        g = torch.Generator(device=DEV).manual_seed(5000 + k)
        for n, l in convs(model): l.weight.copy_(base[n] + torch.randn(base[n].shape, generator=g, device=DEV) * dose * wm[n])
        vals.append(evaluate(model, pairs, sigma)[1] / triv)
    for n, l in convs(model): l.weight.copy_(base[n])
    v = np.array(vals); return {'mean': float(v.mean()), 'median': float(np.median(v)), 'std': float(v.std(ddof=1))}

# ---------------- Part 1: clip once, measure ----------------
p1_path = f'{OUT}/step26_part1.json'
if os.path.exists(p1_path): part1 = json.load(open(p1_path)); print('Part 1 loaded')
else:
    part1 = {}
    for sigma in NETS:
        pairs = set12_noisy(sigma); floor = 20 * math.log10(255.0 / sigma)
        for alpha in ALPHAS:
            m = clip_digital(load_digital(find_ckpt(sigma)), alpha)
            A, mse, rho = evaluate(m, pairs, sigma)
            rec = {'alpha': alpha, 'A_digital': A, 'rho': rho, 'wmax': wmax_max(m), 'floor': floor, 'R': {}}
            for d in DOSES[sigma]: rec['R'][f'{d:.2f}'] = R_stats(m, d, pairs, sigma)
            part1[f'{sigma}_{alpha}'] = rec
            rtxt = ', '.join('R@%.2f=%.2f (median %.2f)' % (d, rec['R']['%.2f' % d]['mean'], rec['R']['%.2f' % d]['median']) for d in DOSES[sigma])
            print(f'DnCNN-{sigma} clip alpha={alpha}: digital {A:.2f} dB (floor {floor:.2f}), w_max {rec["wmax"]:.3f}, ' + rtxt, flush=True)
            del m; torch.cuda.empty_cache()
    json.dump(part1, open(p1_path, 'w'), indent=1)

# ---------------- Part 2: HWA with clip + remap ----------------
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

def run_one(sigma, alpha, sigma_w):
    name = f'DnCNN{sigma}_clip{alpha}_s{sigma_w:.2f}'; done = f'{OUT}/{name}.json'
    if os.path.exists(done): print('done already:', name); return
    pairs = set12_noisy(sigma); floor = 20 * math.log10(255.0 / sigma)
    torch.manual_seed(0); rng = np.random.default_rng(0)
    template = clip_digital(load_digital(find_ckpt(sigma)), alpha)     # start from the clipped weights, as the recipe would
    analog = make_analog(clip_digital(load_digital(find_ckpt(sigma)), alpha), sigma_w, alpha)
    opt = AnalogAdam(analog.parameters(), lr=LR); opt.regroup_param_groups(analog)
    t0 = time.time(); curve = []; analog.train()
    for step in range(1, STEPS + 1):
        clean, noisy = batch_crops(rng, sigma)
        opt.zero_grad(); loss = F.mse_loss(analog(noisy), clean); loss.backward(); opt.step()
        if step in READ_AT:
            analog.eval(); dig = read_back(analog, template); p, mse, rho = evaluate(dig, pairs, sigma); analog.train()
            curve.append({'step': step, 'C_dig': p, 'rho': rho, 'loss': float(loss), 'wmax': wmax_max(dig)})
            print(f'  {name} step {step:4d}  C_dig {p:6.2f}  rho {rho:.4f}  loss {float(loss):.4f}  w_max {wmax_max(dig):.3f}', flush=True)
    res = {'name': name, 'sigma': sigma, 'alpha': alpha, 'sigma_w': sigma_w, 'floor': floor, 'C_dig': curve[-1]['C_dig'],
           'rho_Cdig': curve[-1]['rho'], 'wmax_end': curve[-1]['wmax'], 'curve': curve, 'seconds': time.time() - t0}
    json.dump(res, open(done, 'w'), indent=1)
    print(f'FINISHED {name}: C_dig {res["C_dig"]:.2f} dB (floor {floor:.2f})  rho {res["rho_Cdig"]:.4f}  ({res["seconds"]/60:.1f} min)')
    del analog, opt; torch.cuda.empty_cache()

for sigma in NETS:
    for alpha in ALPHAS:
        for d in DOSES[sigma]: run_one(sigma, alpha, d)

rows = [json.load(open(f)) for f in sorted(glob.glob(f'{OUT}/DnCNN*_clip*.json'))]
print('\n==== step26 summary ====')
print(f'{"run":28s} {"digital":>8s} {"R(mean)":>8s} {"C_dig":>7s} {"rho":>7s} {"w_max":>6s}')
for r in rows:
    p = part1[f'{r["sigma"]}_{r["alpha"]}']; Rm = p['R']['%.2f' % r['sigma_w']]['mean']
    print(f'{r["name"]:28s} {p["A_digital"]:8.2f} {Rm:8.2f} {r["C_dig"]:7.2f} {r["rho_Cdig"]:7.4f} {r["wmax_end"]:6.3f}')
json.dump({'part1': part1, 'runs': rows}, open(f'{OUT}/step26_summary.json', 'w'), indent=1)
print('saved', f'{OUT}/step26_summary.json')
