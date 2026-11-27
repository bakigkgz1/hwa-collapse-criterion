# step29d: does a classifier reach the trivial value of the noisy objective by shrinking its logits?
#   For three classifier runs with R > 1, compare the digital read-back before and after 400 HWA steps:
#   accuracy, digital cross-entropy, mean top-1 minus top-2 logit margin, logit std, last-layer weight norm.
# Approximate run time on an L4: 5 min.
import os, json, glob, math, time, pickle, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
exec(open('/content/step29b.py').read().split('rows = []')[0])     # VGG8, data, helpers, make_analog
OUT = f'{ROOT}/results/paper7_step29'
# ---- ResNet-18 (weiaicunzai) for the CIFAR-10 point at sigma_w = 0.20 ----
class BasicBlock(nn.Module):
    def __init__(self, i, o, stride=1):
        super().__init__()
        self.residual_function = nn.Sequential(nn.Conv2d(i, o, 3, stride, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True), nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o))
        self.shortcut = nn.Sequential() if stride == 1 and i == o else nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))
    def forward(self, x): return F.relu(self.residual_function(x) + self.shortcut(x))
class ResNet18C(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(3, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.conv2_x = nn.Sequential(BasicBlock(64, 64), BasicBlock(64, 64)); self.conv3_x = nn.Sequential(BasicBlock(64, 128, 2), BasicBlock(128, 128))
        self.conv4_x = nn.Sequential(BasicBlock(128, 256, 2), BasicBlock(256, 256)); self.conv5_x = nn.Sequential(BasicBlock(256, 512, 2), BasicBlock(512, 512))
        self.avg_pool = nn.AdaptiveAvgPool2d(1); self.fc = nn.Linear(512, num_classes)
    def forward(self, x): return self.fc(torch.flatten(self.avg_pool(self.conv5_x(self.conv4_x(self.conv3_x(self.conv2_x(self.conv1(x)))))), 1))
def load_resnet():
    m = ResNet18C(10); sd = torch.load(f'{ROOT}/weights/resnet18_cifar10_seed5678.pth', map_location='cpu', weights_only=False)
    for k in ('state_dict', 'model', 'net', 'params'):
        if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict): sd = sd[k]
    m.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()}); return m.to(DEV).eval()

@torch.no_grad()
def logit_stats(model, xte, yte, nm, n=2000):
    model.eval(); accs, ces, margins, stds = 0, 0.0, [], []
    for i in range(0, n, 500):
        xb = normalize(torch.from_numpy(xte[i:i + 500]).to(DEV), nm); yb = torch.from_numpy(yte[i:i + 500]).to(DEV); z = model(xb)
        accs += int((z.argmax(1) == yb).sum()); ces += float(F.cross_entropy(z, yb, reduction='sum'))
        top2 = z.topk(2, dim=1).values; margins.append((top2[:, 0] - top2[:, 1]).cpu()); stds.append(z.std(1).cpu())
    return {'acc': 100.0 * accs / n, 'digital_CE': ces / n, 'margin': float(torch.cat(margins).mean()), 'logit_std': float(torch.cat(stds).mean())}
def last_layer(model):
    lin = [l for _, l in model.named_modules() if isinstance(l, nn.Linear)][-1]; return float(lin.weight.norm())
@torch.no_grad()
def read_back_generic(analog, template):
    dig = type(template)(template.fc.out_features if hasattr(template, 'fc') else template.classifier[-1].out_features).to(DEV)
    dig.load_state_dict(template.state_dict())
    for name, mod in dig.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            res = analog.get_submodule(name).get_weights(); w = res[0] if isinstance(res, (tuple, list)) else res; b = res[1] if isinstance(res, (tuple, list)) and len(res) > 1 else None
            mod.weight.copy_(w.reshape(mod.weight.shape).to(DEV))
            if b is not None and mod.bias is not None: mod.bias.copy_(b.reshape(mod.bias.shape).to(DEV))
        elif isinstance(mod, nn.BatchNorm2d): mod.load_state_dict(analog.get_submodule(name).state_dict())
    return dig.eval()

jobs = [('VGG-8 / CIFAR-10', 'cifar10', lambda: load_digital('cifar10'), 0.15, json.load(open(f'{OUT}/vgg8_cifar10_R.json'))['norm']),
        ('VGG-8 / CIFAR-100', 'cifar100', lambda: load_digital('cifar100'), 0.10, json.load(open(f'{OUT}/vgg8_cifar100_R.json'))['norm']),
        ('ResNet-18 / CIFAR-10', 'cifar10', load_resnet, 0.20, 'half')]
out = {}
for label, ds, loader, sigma_w, nm in jobs:
    xtr, ytr, xte, yte = load_cifar(ds); K = 10 if ds == 'cifar10' else 100
    template = loader(); before = logit_stats(template, xte, yte, nm); before['last_layer_norm'] = last_layer(template)
    torch.manual_seed(0); np.random.seed(0); analog = make_analog(loader(), sigma_w); opt = AnalogAdam(analog.parameters(), lr=LR); opt.regroup_param_groups(analog); analog.train()
    noisy_loss = []
    for step in range(1, 401):
        idx = np.random.randint(0, len(xtr), BATCH); xb = augment(torch.from_numpy(xtr[idx]).to(DEV)); yb = torch.from_numpy(ytr[idx]).to(DEV)
        opt.zero_grad(); loss = F.cross_entropy(analog(normalize(xb, nm)), yb); loss.backward(); opt.step(); noisy_loss.append(float(loss))
    dig = read_back_generic(analog, template); after = logit_stats(dig, xte, yte, nm); after['last_layer_norm'] = last_layer(dig)
    rec = {'sigma_w': sigma_w, 'ln_K': math.log(K), 'noisy_loss_last50': float(np.mean(noisy_loss[-50:])), 'before': before, 'after': after}; out[label] = rec
    print(f'\n{label}  sigma_w = {sigma_w}  (ln K = {math.log(K):.2f}, noisy training loss over the last 50 steps = {rec["noisy_loss_last50"]:.2f})')
    print(f'{"":22s} {"acc":>7s} {"digital CE":>11s} {"margin":>8s} {"logit std":>10s} {"last-layer |W|":>15s}')
    for tag, d in (('before HWA', before), ('after 400 steps', after)):
        print(f'{tag:22s} {d["acc"]:7.2f} {d["digital_CE"]:11.3f} {d["margin"]:8.2f} {d["logit_std"]:10.2f} {d["last_layer_norm"]:15.2f}')
    del analog, opt; torch.cuda.empty_cache()
json.dump(out, open(f'{OUT}/step29d_logit_shrink.json', 'w'), indent=1); print('\nsaved', f'{OUT}/step29d_logit_shrink.json')
