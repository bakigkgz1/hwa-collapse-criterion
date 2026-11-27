# step30: R statistics with 100 noise draws at the critical doses (referee: draw count, heavy tails, confidence intervals).
#   KAIR DnCNN-15 / 25 / 50 at the Table 3 and Table 5 doses and at 0.10; clamped loss on Set12 as in the paper.
#   Reports mean with bootstrap 95% CI, median, the mean after 20 / 50 / 100 draws, and the full draw list.
# Approximate run time on an L4: 12-15 min.
import os, json, glob, math, numpy as np, torch, torch.nn as nn
from PIL import Image
ROOT = '/content/drive/MyDrive/Paper5_DNN_Neurosim'; OUT = f'{ROOT}/results/paper7_step30'; os.makedirs(OUT, exist_ok=True)
DEV = 'cuda'; N_DRAWS = 100
DOSES = {15: [0.0274, 0.028, 0.0329, 0.0378, 0.05, 0.10], 25: [0.03, 0.04, 0.05, 0.06, 0.07, 0.10], 50: [0.044, 0.0509, 0.0551, 0.07, 0.10]}
class DnCNN(nn.Module):
    def __init__(self, nb=17, nc=64):
        super().__init__(); L = [nn.Conv2d(1, nc, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(nb - 2): L += [nn.Conv2d(nc, nc, 3, padding=1), nn.ReLU(inplace=True)]
        L += [nn.Conv2d(nc, 1, 3, padding=1)]; self.model = nn.Sequential(*L)
    def forward(self, x): return x - self.model(x)
def load(sigma):
    p = [q for q in sorted(glob.glob(f'{ROOT}/weights/*ncnn*{sigma}*.pth')) if 'resnet' not in q.lower()][0]
    m = DnCNN(); sd = torch.load(p, map_location='cpu', weights_only=True); sd = sd.get('params', sd)
    m.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()}); return m.to(DEV).eval()
set12 = [np.asarray(Image.open(p).convert('L'), dtype=np.float32) / 255 for p in sorted(glob.glob(f'{ROOT}/data/Set12/*.png')) + sorted(glob.glob(f'{ROOT}/data/Set12/*.tif'))]; assert len(set12) == 12
out = {}
for sigma in (15, 25, 50):
    m = load(sigma); rng = np.random.default_rng(0)
    pairs = [(torch.from_numpy(c)[None, None].to(DEV), torch.from_numpy(c + rng.standard_normal(c.shape).astype(np.float32) * sigma / 255).to(DEV)[None, None]) for c in set12]
    triv = (sigma / 255) ** 2; convs = [(n, l) for n, l in m.named_modules() if isinstance(l, nn.Conv2d)]
    base = {n: l.weight.detach().clone() for n, l in convs}; wm = {n: float(w.abs().max()) for n, w in base.items()}
    out[str(sigma)] = {}
    print(f'\n=== DnCNN-{sigma} ===\n{"dose":>7s} {"mean":>8s} {"95% CI of mean":>18s} {"median":>8s} {"sd":>8s} {"mean@20":>8s} {"mean@50":>8s} {"P(draw>1)":>10s}')
    with torch.no_grad():
        for d in DOSES[sigma]:
            vals = []
            for k in range(N_DRAWS):
                g = torch.Generator(device=DEV).manual_seed(5000 + k)
                for n, l in convs: l.weight.copy_(base[n] + torch.randn(base[n].shape, generator=g, device=DEV) * d * wm[n])
                lc, cnt = 0.0, 0
                for clean, noisy in pairs: y = m(noisy).clamp(0, 1); lc += float(((y - clean) ** 2).sum()); cnt += clean.numel()
                vals.append(lc / cnt / triv)
            for n, l in convs: l.weight.copy_(base[n])
            v = np.array(vals); brng = np.random.default_rng(1); boots = np.array([brng.choice(v, len(v)).mean() for _ in range(5000)])
            rec = {'mean': float(v.mean()), 'ci95': [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))], 'median': float(np.median(v)), 'std': float(v.std(ddof=1)),
                   'mean20': float(v[:20].mean()), 'mean50': float(v[:50].mean()), 'p_above_1': float((v > 1).mean()), 'draws': v.tolist()}
            out[str(sigma)][f'{d:.4f}'] = rec
            print(f'{d:7.4f} {rec["mean"]:8.3f} [{rec["ci95"][0]:7.3f},{rec["ci95"][1]:7.3f}] {rec["median"]:8.3f} {rec["std"]:8.3f} {rec["mean20"]:8.3f} {rec["mean50"]:8.3f} {rec["p_above_1"]:10.2f}', flush=True)
    del m; torch.cuda.empty_cache()
json.dump(out, open(f'{OUT}/step30_R100.json', 'w'), indent=1); print('saved', f'{OUT}/step30_R100.json')
