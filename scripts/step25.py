# =====================================================================
# step25: absorbing-threshold generality (referee M4 + M2)
#   DnCNN-15 and DnCNN-50 (KAIR checkpoints), Series II protocol.
#   Part 1: R on a fine dose grid with 10 noise draws (mean, std).
#   Part 2: at the doses where R ~ 1.5, 2.5 and 4 (chosen from Part 1),
#           2000-step HWA runs with 3 training seeds each,
#           digital read-back along the run, escape step, rho.
#   Resumable: every finished run is a JSON on Drive, every running
#   run is checkpointed every 250 steps. Re-running the cell continues.
# Approximate run time on an L4: Part 1 ~10 min, Part 2 ~2.5-3 h.
# =====================================================================
import os, sys, json, time, glob, math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

ROOT = '/content/drive/MyDrive/Paper5_DNN_Neurosim'
OUT = f'{ROOT}/results/paper7_step25'; os.makedirs(OUT, exist_ok=True)
CKPT_DIR = f'{OUT}/ckpt'; os.makedirs(CKPT_DIR, exist_ok=True)
DEV = 'cuda'
NETS = {15: None, 50: None}
DOSE_GRID = {15: [0.020, 0.025, 0.030, 0.033, 0.036, 0.040, 0.045, 0.050],
             50: [0.040, 0.045, 0.050, 0.055, 0.060, 0.065, 0.070, 0.080, 0.090, 0.100]}
TARGET_R = [1.5, 2.5, 4.0]
TRAIN_SEEDS = [0, 1, 2]
STEPS = 2000
READ_AT = [1, 25, 50, 75, 100, 150, 200, 300, 400, 500, 600, 700, 800, 900, 1000,
           1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000]
N_DRAWS = 10
LR, BATCH, CROP = 1e-4, 8, 64

# ---------------- files ----------------
def find_ckpt(sigma):
    cands = sorted(glob.glob(f'{ROOT}/weights/*dncnn*{sigma}*.pth')) + sorted(glob.glob(f'{ROOT}/weights/*DnCNN*{sigma}*.pth'))
    cands = [c for c in cands if 'resnet' not in c.lower()]
    if not cands:
        print('weights dir:', os.listdir(f'{ROOT}/weights')); raise FileNotFoundError(f'no dncnn checkpoint for sigma {sigma}')
    return cands[0]
for s in NETS: NETS[s] = find_ckpt(s); print('checkpoint', s, NETS[s])

def load_gray(p):
    return np.asarray(Image.open(p).convert('L'), dtype=np.float32) / 255.0
set12 = [load_gray(p) for p in sorted(glob.glob(f'{ROOT}/data/Set12/*.png')) + sorted(glob.glob(f'{ROOT}/data/Set12/*.tif'))]
assert len(set12) == 12, f'Set12 has {len(set12)} images'
train_imgs = [load_gray(p) for p in sorted(glob.glob(f'{ROOT}/data/BSDS500/train/*.jpg'))]
assert len(train_imgs) >= 100, f'BSDS500 train has {len(train_imgs)} images'
print('Set12', len(set12), 'BSDS train', len(train_imgs))

# ---------------- model (KAIR DnCNN, mode R: conv-relu x16, conv) ----------------
class DnCNN(nn.Module):
    def __init__(self, nb=17, nc=64):
        super().__init__()
        L = [nn.Conv2d(1, nc, 3, padding=1, bias=True), nn.ReLU(inplace=True)]
        for _ in range(nb - 2): L += [nn.Conv2d(nc, nc, 3, padding=1, bias=True), nn.ReLU(inplace=True)]
        L += [nn.Conv2d(nc, 1, 3, padding=1, bias=True)]
        self.model = nn.Sequential(*L)
    def forward(self, x): return x - self.model(x)     # denoised image
    def residual(self, x): return self.model(x)

def load_digital(path):
    m = DnCNN()
    sd = torch.load(path, map_location='cpu')
    if 'params' in sd: sd = sd['params']
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    return m.to(DEV).eval()

def psnr(a, b):
    a = np.clip(np.rint(a * 255), 0, 255); b = np.clip(np.rint(b * 255), 0, 255)
    mse = np.mean((a - b) ** 2); return 99.0 if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)

def set12_noisy(sigma, seed=0):
    rng = np.random.default_rng(seed)
    return [(c, c + rng.standard_normal(c.shape).astype(np.float32) * sigma / 255.0) for c in set12]

@torch.no_grad()
def evaluate(model, pairs, sigma):
    """PSNR on uint8, mean MSE on [0,1], residual-energy ratio rho."""
    ps, mses, res_e = [], [], []
    for clean, noisy in pairs:
        x = torch.from_numpy(noisy)[None, None].to(DEV)
        y = model(x); r = x - y
        out = y[0, 0].clamp(0, 1).cpu().numpy()
        ps.append(psnr(out, clean)); mses.append(float(((y[0, 0] - torch.from_numpy(clean).to(DEV)) ** 2).mean()))
        res_e.append(float((r ** 2).mean()))
    rho = math.sqrt(np.mean(res_e)) / (sigma / 255.0)
    return float(np.mean(ps)), float(np.mean(mses)), float(rho)

def wmax_of(model):
    return {n: float(m.weight.detach().abs().max()) for n, m in model.named_modules() if isinstance(m, nn.Conv2d)}

# ---------------- Part 1: R with N_DRAWS draws ----------------
@torch.no_grad()
def R_curve(model, sigma, pairs, doses, n_draws):
    triv = (sigma / 255.0) ** 2
    base = {n: m.weight.detach().clone() for n, m in model.named_modules() if isinstance(m, nn.Conv2d)}
    wm = wmax_of(model); out = {}
    for d in doses:
        losses = []
        for k in range(n_draws):
            g = torch.Generator(device=DEV).manual_seed(1000 + k)
            for n, m in model.named_modules():
                if isinstance(m, nn.Conv2d):
                    m.weight.copy_(base[n] + torch.randn(base[n].shape, generator=g, device=DEV) * d * wm[n])
            losses.append(evaluate(model, pairs, sigma)[1])
        for n, m in model.named_modules():
            if isinstance(m, nn.Conv2d): m.weight.copy_(base[n])
        losses = np.array(losses) / triv
        out[f'{d:.3f}'] = {'R': float(losses.mean()), 'R_std': float(losses.std(ddof=1)), 'R_draws': losses.tolist()}
        print(f'  sigma_w={d:.3f}  R={losses.mean():.3f} +- {losses.std(ddof=1):.3f}')
    return out

def dose_for_R(curve, target):
    """log-log interpolation of the dose at which mean R crosses target."""
    pts = sorted((float(k), v['R']) for k, v in curve.items())
    for (d0, r0), (d1, r1) in zip(pts[:-1], pts[1:]):
        if r0 <= target <= r1 and r0 > 0:
            t = (math.log(target) - math.log(r0)) / (math.log(r1) - math.log(r0))
            return float(math.exp(math.log(d0) + t * (math.log(d1) - math.log(d0))))
    return None

part1_path = f'{OUT}/step25_part1_R.json'
if os.path.exists(part1_path):
    part1 = json.load(open(part1_path)); print('Part 1 loaded from Drive')
else:
    part1 = {}
    for sigma in NETS:
        print(f'\n=== Part 1: DnCNN-{sigma} R curve, {N_DRAWS} draws ===')
        m = load_digital(NETS[sigma]); pairs = set12_noisy(sigma)
        A, clean_mse, rho_A = evaluate(m, pairs, sigma)
        floor = 20 * math.log10(255.0 / sigma)
        curve = R_curve(m, sigma, pairs, DOSE_GRID[sigma], N_DRAWS)
        doses = {f'{t}': dose_for_R(curve, t) for t in TARGET_R}
        part1[str(sigma)] = {'ckpt': NETS[sigma], 'A': A, 'clean_mse': clean_mse, 'rho_A': rho_A, 'floor': floor,
                             'trivial': (sigma / 255.0) ** 2, 'wmax': max(wmax_of(m).values()), 'curve': curve, 'dose_for_R': doses}
        print('  A =', round(A, 3), 'floor =', round(floor, 3), 'doses for R', TARGET_R, '->', doses)
        del m; torch.cuda.empty_cache()
    json.dump(part1, open(part1_path, 'w'), indent=1); print('Part 1 saved')

# ---------------- Part 2: long HWA runs ----------------
from aihwkit.nn.conversion import convert_to_analog
from aihwkit.simulator.configs import TorchInferenceRPUConfig, WeightModifierType
from aihwkit.inference import PCMLikeNoiseModel
from aihwkit.optim import AnalogAdam

def make_analog(digital, sigma_w):
    rpu = TorchInferenceRPUConfig()
    rpu.noise_model = PCMLikeNoiseModel(g_max=25.0)
    rpu.mapping.digital_bias = True
    rpu.modifier.type = WeightModifierType.ADD_NORMAL
    rpu.modifier.std_dev = sigma_w
    rpu.modifier.rel_to_actual_wmax = True
    return convert_to_analog(digital, rpu).to(DEV)

@torch.no_grad()
def read_back(analog, template):
    """copy analog tile weights (digital values, no programming noise) into a fresh DnCNN."""
    dig = DnCNN().to(DEV).eval()
    dig.load_state_dict(template.state_dict())
    for name, mod in dig.named_modules():
        if not isinstance(mod, nn.Conv2d) or name == '': continue
        a = analog.get_submodule(name)
        res = a.get_weights()
        w = res[0] if isinstance(res, (tuple, list)) else res
        b = res[1] if isinstance(res, (tuple, list)) and len(res) > 1 else None
        mod.weight.copy_(w.reshape(mod.weight.shape).to(DEV))
        if b is not None and mod.bias is not None: mod.bias.copy_(b.reshape(mod.bias.shape).to(DEV))
    return dig

def batch_crops(rng, sigma):
    xs = []
    for _ in range(BATCH):
        im = train_imgs[rng.integers(len(train_imgs))]
        H, W = im.shape; i = rng.integers(0, H - CROP + 1); j = rng.integers(0, W - CROP + 1)
        c = im[i:i + CROP, j:j + CROP]
        if rng.random() < 0.5: c = c[:, ::-1]
        xs.append(np.ascontiguousarray(c))
    clean = torch.from_numpy(np.stack(xs))[:, None].to(DEV)
    noisy = clean + torch.randn_like(clean) * sigma / 255.0
    return clean, noisy

def run_one(sigma, sigma_w, tag, seed):
    name = f'DnCNN{sigma}_s{sigma_w:.4f}_R{tag}_seed{seed}'
    done = f'{OUT}/{name}.json'
    if os.path.exists(done): print('done already:', name); return
    ck = f'{CKPT_DIR}/{name}.pt'
    pairs = set12_noisy(sigma); info = part1[str(sigma)]; floor = info['floor']
    torch.manual_seed(seed); np.random.seed(seed)
    digital = load_digital(NETS[sigma])            # template for read-back
    analog = make_analog(load_digital(NETS[sigma]), sigma_w)
    opt = AnalogAdam(analog.parameters(), lr=LR); opt.regroup_param_groups(analog)
    rng = np.random.default_rng(seed); step0 = 0; curve = []; t_prev = 0.0
    if os.path.exists(ck):
        try:
            st = torch.load(ck, map_location='cpu', weights_only=False)
            analog.load_state_dict(st['model']); opt.load_state_dict(st['opt'])
            step0 = st['step']; curve = st['curve']; rng = np.random.default_rng(); rng.bit_generator.state = st['rng']; t_prev = st['seconds']
            torch.set_rng_state(st['torch_rng']); torch.cuda.set_rng_state(st['cuda_rng'])
            print(f'  resumed {name} at step {step0}')
        except Exception as e:
            print('  checkpoint unusable, restarting run:', repr(e)); step0 = 0; curve = []; t_prev = 0.0
    t0 = time.time(); analog.train()
    for step in range(step0 + 1, STEPS + 1):
        clean, noisy = batch_crops(rng, sigma)
        opt.zero_grad(); loss = F.mse_loss(analog(noisy), clean); loss.backward(); opt.step()
        if step in READ_AT:
            analog.eval(); dig = read_back(analog, digital); p, mse, rho = evaluate(dig, pairs, sigma); analog.train()
            curve.append({'step': step, 'C_dig': p, 'rho': rho, 'loss': float(loss)})
            print(f'  {name} step {step:5d}  C_dig {p:6.2f} dB  rho {rho:.4f}  loss {float(loss):.4f}', flush=True)
        if step % 250 == 0 and step < STEPS:
            torch.save({'model': analog.state_dict(), 'opt': opt.state_dict(), 'step': step, 'curve': curve,
                        'rng': rng.bit_generator.state, 'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state(),
                        'seconds': t_prev + time.time() - t0}, ck)
    reached = [c for c in curve if c['C_dig'] <= floor + 1.1]
    escape = None
    if reached:
        s_hit = reached[0]['step']
        later = [c for c in curve if c['step'] > s_hit and c['C_dig'] > floor + 1.3]
        escape = later[0]['step'] if later else None
    res = {'name': name, 'sigma': sigma, 'sigma_w': sigma_w, 'target_R': tag, 'seed': seed, 'steps': STEPS,
           'R_mean': None, 'floor': floor, 'A': info['A'], 'C_dig': curve[-1]['C_dig'], 'rho_Cdig': curve[-1]['rho'],
           'min_Cdig': min(c['C_dig'] for c in curve), 'reached_floor': bool(reached), 'escape_step': escape,
           'curve': curve, 'seconds': t_prev + time.time() - t0}
    json.dump(res, open(done, 'w'), indent=1)
    if os.path.exists(ck): os.remove(ck)
    print(f'FINISHED {name}: C_dig {res["C_dig"]:.2f} dB  rho {res["rho_Cdig"]:.4f}  reached floor {bool(reached)}  escape {escape}  ({res["seconds"]/60:.1f} min)')
    del analog, opt, digital; torch.cuda.empty_cache()

for sigma in NETS:
    for tag in TARGET_R:
        d = part1[str(sigma)]['dose_for_R'][str(tag)]
        if d is None: print(f'DnCNN-{sigma}: no dose on the grid for R={tag}, skipped'); continue
        d = round(d, 4)
        for seed in TRAIN_SEEDS:
            run_one(sigma, d, tag, seed)

# ---------------- summary ----------------
rows = []
for f in sorted(glob.glob(f'{OUT}/DnCNN*_seed*.json')):
    r = json.load(open(f)); rows.append(r)
print('\n==== step25 summary ====')
print(f'{"run":40s} {"C_dig":>7s} {"rho":>8s} {"floor?":>7s} {"escape":>7s}')
for r in rows:
    print(f'{r["name"]:40s} {r["C_dig"]:7.2f} {r["rho_Cdig"]:8.4f} {str(r["reached_floor"]):>7s} {str(r["escape_step"]):>7s}')
json.dump({'part1': part1, 'runs': rows}, open(f'{OUT}/step25_summary.json', 'w'), indent=1)
print('saved', f'{OUT}/step25_summary.json')
