# step28: R for the direct-image network (KAIR FFDNet, grayscale), trivial solution = zero image.
#   L_triv = mean(clean^2) on Set12 (the loss of emitting zeros); L_noisy from 20 Gaussian draws
#   at relative std 0.03 / 0.05 / 0.07 / 0.10, outputs clamped to [0,1] as in the paper.
# Approximate run time: 2 min on any GPU.
import os, glob, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
ROOT = '/content/drive/MyDrive/Paper5_DNN_Neurosim'; OUT = f'{ROOT}/results/paper7_step28'; os.makedirs(OUT, exist_ok=True)
DEV = 'cuda'; SIGMA = 25; DOSES = [0.03, 0.05, 0.07, 0.10]; N_DRAWS = 20

class FFDNet(nn.Module):           # KAIR FFDNet, in_nc=1, out_nc=1, nc=64, nb=15, act_mode='R'
    def __init__(self, in_nc=1, out_nc=1, nc=64, nb=15):
        super().__init__(); self.sf = 2
        L = [nn.Conv2d(in_nc * 4 + 1, nc, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(nb - 2): L += [nn.Conv2d(nc, nc, 3, padding=1), nn.ReLU(inplace=True)]
        L += [nn.Conv2d(nc, out_nc * 4, 3, padding=1)]
        self.model = nn.Sequential(*L)
    def forward(self, x, sigma):
        h, w = x.shape[-2:]; ph, pw = (2 - h % 2) % 2, (2 - w % 2) % 2
        x = F.pad(x, (0, pw, 0, ph), mode='replicate')
        x = F.pixel_unshuffle(x, 2); m = sigma.repeat(1, 1, x.shape[-2], x.shape[-1])
        x = self.model(torch.cat((x, m), 1)); x = F.pixel_shuffle(x, 2)
        return x[..., :h, :w]

cands = [p for p in glob.glob(f'{ROOT}/**/*.pth', recursive=True) if 'ffdnet' in os.path.basename(p).lower()]
if not cands:
    import urllib.request
    url = 'https://github.com/cszn/KAIR/releases/download/v1.0/ffdnet_gray.pth'; dst = f'{ROOT}/weights/ffdnet_gray.pth'
    print('downloading', url, flush=True); urllib.request.urlretrieve(url, dst); cands = [dst]
path = ([c for c in cands if 'gray' in c.lower()] or cands)[0]; print('checkpoint', path)
m = FFDNet(); sd = torch.load(path, map_location='cpu', weights_only=True)
if 'params' in sd: sd = sd['params']
m.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()}); m = m.to(DEV).eval()

def load_gray(p): return np.asarray(Image.open(p).convert('L'), dtype=np.float32) / 255.0
set12 = [load_gray(p) for p in sorted(glob.glob(f'{ROOT}/data/Set12/*.png')) + sorted(glob.glob(f'{ROOT}/data/Set12/*.tif'))]; assert len(set12) == 12
rng = np.random.default_rng(0)
pairs = [(torch.from_numpy(c)[None, None].to(DEV), torch.from_numpy(c + rng.standard_normal(c.shape).astype(np.float32) * SIGMA / 255).to(DEV)[None, None]) for c in set12]
sig = torch.full((1, 1, 1, 1), SIGMA / 255.0, device=DEV)

def psnr(a, b):
    a = np.clip(np.rint(a * 255), 0, 255); b = np.clip(np.rint(b * 255), 0, 255); mse = np.mean((a - b) ** 2); return 10 * math.log10(255 ** 2 / mse)
@torch.no_grad()
def evaluate():
    ps, lc, n = [], 0.0, 0
    for clean, noisy in pairs:
        y = m(noisy, sig); ps.append(psnr(y[0, 0].clamp(0, 1).cpu().numpy(), clean[0, 0].cpu().numpy()))
        lc += float(((y.clamp(0, 1) - clean) ** 2).sum()); n += clean.numel()
    return float(np.mean(ps)), lc / n

A, Lclean = evaluate()
Ltriv = float(sum(float((c ** 2).sum()) for c, _ in pairs) / sum(c.numel() for c, _ in pairs))
Lnoise_in = float(sum(float(((nz.clamp(0, 1) - c) ** 2).sum()) for c, nz in pairs) / sum(c.numel() for c, _ in pairs))
zero_psnr = float(np.mean([psnr(np.zeros_like(c[0, 0].cpu().numpy()), c[0, 0].cpu().numpy()) for c, _ in pairs]))
print(f'digital PSNR {A:.2f} dB, clean loss {Lclean:.5f}, trivial (zero-image) loss {Ltriv:.4f}  (zero image scores {zero_psnr:.2f} dB), input-noise loss {Lnoise_in:.5f}')
print(f'clean loss / trivial = {Lclean / Ltriv:.4f}')
convs = [(n_, l) for n_, l in m.named_modules() if isinstance(l, nn.Conv2d)]
base = {n_: l.weight.detach().clone() for n_, l in convs}; wm = {n_: float(w.abs().max()) for n_, w in base.items()}
print('w_max', max(wm.values()))
res = {'A': A, 'clean_loss': Lclean, 'trivial_loss': Ltriv, 'zero_image_psnr': zero_psnr, 'wmax': max(wm.values()), 'R': {}}
with torch.no_grad():
    for d in DOSES:
        vals = []
        for k in range(N_DRAWS):
            g = torch.Generator(device=DEV).manual_seed(5000 + k)
            for n_, l in convs: l.weight.copy_(base[n_] + torch.randn(base[n_].shape, generator=g, device=DEV) * d * wm[n_])
            vals.append(evaluate()[1] / Ltriv)
        for n_, l in convs: l.weight.copy_(base[n_])
        v = np.array(vals); res['R'][f'{d:.2f}'] = {'mean': float(v.mean()), 'median': float(np.median(v)), 'std': float(v.std(ddof=1)), 'draws': v.tolist()}
        print(f'sigma_w={d:.2f}  R mean {v.mean():.3f}  median {np.median(v):.3f}  std {v.std(ddof=1):.3f}')
import json; json.dump(res, open(f'{OUT}/step28_ffdnet_R.json', 'w'), indent=1); print('saved', f'{OUT}/step28_ffdnet_R.json')
