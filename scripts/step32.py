# =====================================================================
# step32: image panel for Fig. 2 of Section 5.1: one Set12 image through KAIR DnCNN-25 digital, after HWA at the toolkit dose 0.10,
#   at the safe dose 0.04 and with Rasch-style clipping (alpha 2.5) at 0.10; seed 0, same recipe as Series II. Saves the outputs
#   (npz) and a preview PNG. Approximate run time: T4 about 10 min (three 400-step runs).
#   Resumable: each trained read-back is saved to Drive; re-running skips finished runs.
# =====================================================================
import os, json, glob, math, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

ROOT = '/content/drive/MyDrive/Paper5_DNN_Neurosim'
OUT = f'{ROOT}/results/paper7_step32'; os.makedirs(OUT, exist_ok=True)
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


def train(path, sigma, alpha, sigma_w, seed=0):
    tag = f'DnCNN{sigma}_clip{alpha}_s{sigma_w:.3f}'; ck = f'{OUT}/{tag}_readback.pth'
    template = clip_digital(load_digital(path), alpha)
    if os.path.exists(ck): template.load_state_dict(torch.load(ck, map_location=DEV)); print('loaded', tag); return template
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    analog = make_analog(clip_digital(load_digital(path), alpha), sigma_w, alpha)
    opt = AnalogAdam(analog.parameters(), lr=LR); opt.regroup_param_groups(analog); analog.train(); t0 = time.time()
    for step in range(1, STEPS + 1):
        clean, noisy = batch_crops(rng, sigma); opt.zero_grad(); loss = F.mse_loss(analog(noisy), clean); loss.backward(); opt.step()
        if step % 100 == 0: print(f'  {tag} step {step}  loss/Ltriv {float(loss)/(sigma/255)**2:.3f}', flush=True)
    analog.eval(); dig = read_back(analog, template); torch.save(dig.state_dict(), ck)
    print(f'FINISHED {tag} ({(time.time()-t0)/60:.1f} min)'); del analog, opt; torch.cuda.empty_cache(); return dig

sigma = 25; path = kair_ckpt(25); pairs = set12_noisy(sigma); IMG = 6     # Set12 index (sorted file order)
nets = {'digital': load_digital(path), 'toolkit_0.10': train(path, sigma, None, 0.10), 'safe_0.04': train(path, sigma, None, 0.04), 'clip2.5_0.10': train(path, sigma, 2.5, 0.10)}
clean, noisy = pairs[IMG]; out = {'clean': clean, 'noisy': noisy}; stats = {}
with torch.no_grad():
    for k, m in nets.items():
        y = m(torch.from_numpy(noisy)[None, None].to(DEV))[0, 0].clamp(0, 1).cpu().numpy(); out[k] = y
        stats[k] = {'psnr_img': psnr(y, clean), 'psnr_set12': evaluate(m, pairs, sigma)[0], 'rho_set12': evaluate(m, pairs, sigma)[2]}
stats['noisy'] = {'psnr_img': psnr(noisy, clean)}; stats['floor_set12'] = 20 * math.log10(255 / sigma)
print(json.dumps(stats, indent=1))
np.savez_compressed(f'{OUT}/step32_panel.npz', **out); json.dump(stats, open(f'{OUT}/step32_stats.json', 'w'), indent=1)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 6, figsize=(15, 3))
for ax, k in zip(axs, ['clean', 'noisy', 'digital', 'toolkit_0.10', 'safe_0.04', 'clip2.5_0.10']):
    ax.imshow(out[k], cmap='gray', vmin=0, vmax=1); ax.set_title(f"{k} {stats.get(k, {}).get('psnr_img', 0):.2f} dB" if k != 'clean' else 'clean', fontsize=8); ax.axis('off')
fig.savefig(f'{OUT}/step32_preview.png', dpi=150, bbox_inches='tight'); print('saved', OUT)
from google.colab import files as cf; cf.download(f'{OUT}/step32_panel.npz'); cf.download(f'{OUT}/step32_stats.json')
