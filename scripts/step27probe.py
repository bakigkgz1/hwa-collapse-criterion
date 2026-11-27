# step27 probe: find the input preprocessing that reproduces the paper's digital ceilings
# (95.05% for resnet18_cifar10_seed5678, 78.04% for the CIFAR-100 checkpoint). ~2 min on any GPU.
import os, glob, pickle, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ROOT = '/content/drive/MyDrive/Paper5_DNN_Neurosim'; DEV = 'cuda'

class BasicBlock(nn.Module):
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
        self.conv2_x = nn.Sequential(BasicBlock(64, 64), BasicBlock(64, 64)); self.conv3_x = nn.Sequential(BasicBlock(64, 128, 2), BasicBlock(128, 128))
        self.conv4_x = nn.Sequential(BasicBlock(128, 256, 2), BasicBlock(256, 256)); self.conv5_x = nn.Sequential(BasicBlock(256, 512, 2), BasicBlock(512, 512))
        self.avg_pool = nn.AdaptiveAvgPool2d(1); self.fc = nn.Linear(512, num_classes)
    def forward(self, x):
        x = self.conv5_x(self.conv4_x(self.conv3_x(self.conv2_x(self.conv1(x))))); return self.fc(torch.flatten(self.avg_pool(x), 1))

def unp(p):
    with open(p, 'rb') as f: return pickle.load(f, encoding='latin1')
def test_set(ds):
    if ds == 'cifar10':
        d = glob.glob(f'{ROOT}/data/**/cifar-10-batches-py/test_batch', recursive=True)[0]; te = unp(d); y = np.array(te['labels'])
    else:
        d = glob.glob(f'{ROOT}/data/**/cifar-100-python/test', recursive=True)[0]; te = unp(d); y = np.array(te['fine_labels'])
    x = te['data'].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    return x[:2000], y[:2000]

def ckpts(ds):
    c = sorted(glob.glob(f'{ROOT}/weights/resnet18_{ds}*.pth') + glob.glob(f'{ROOT}/results/**/*{ds}*.pth', recursive=True))
    if ds == 'cifar10': c = [p for p in c if 'cifar100' not in p]
    return c
def load(ds, p):
    m = ResNet18C(10 if ds == 'cifar10' else 100); sd = torch.load(p, map_location='cpu', weights_only=False)
    for k in ('state_dict', 'model', 'net', 'params', 'model_state_dict'):
        if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict): sd = sd[k]
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    try: m.load_state_dict(sd)
    except Exception as e: print('  cannot load', p, str(e)[:80]); return None
    return m.to(DEV).eval()

C10 = ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)); C10b = ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
C100 = ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)); HALF = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
PRE = {'none [0,1]': lambda x: x, 'c10 mean/std': lambda x: nrm(x, C10), 'c10 mean/std(0.20)': lambda x: nrm(x, C10b), 'c100 mean/std': lambda x: nrm(x, C100),
       '(x-0.5)/0.5': lambda x: nrm(x, HALF), 'mean only c10': lambda x: nrm(x, (C10[0], (1, 1, 1))), '[0,255]': lambda x: x * 255,
       'BGR none': lambda x: x.flip(1), 'BGR c10 mean/std': lambda x: nrm(x.flip(1), C10), 'HWC-misread': lambda x: x.view(x.shape[0], 32, 32, 3).permute(0, 3, 1, 2)}
def nrm(x, ms):
    m = torch.tensor(ms[0], device=x.device).view(1, 3, 1, 1); s = torch.tensor(ms[1], device=x.device).view(1, 3, 1, 1); return (x - m) / s

@torch.no_grad()
def acc(m, x, y, f, bn_batch=False):
    if bn_batch: m.train()
    else: m.eval()
    c = 0
    for i in range(0, len(x), 500):
        xb = f(torch.from_numpy(x[i:i + 500]).to(DEV)); c += int((m(xb).argmax(1).cpu().numpy() == y[i:i + 500]).sum())
    m.eval(); return 100.0 * c / len(x)

for ds in ('cifar10', 'cifar100'):
    x, y = test_set(ds); print(f'\n=== {ds}: accuracy on first 2000 test images ===')
    for p in ckpts(ds):
        m = load(ds, p)
        if m is None: continue
        row = {k: acc(m, x, y, f) for k, f in PRE.items()}; row['c10 mean/std + BN batch-stats'] = acc(m, x, y, PRE['c10 mean/std'], bn_batch=True)
        best = max(row, key=row.get)
        print(f'{os.path.relpath(p, ROOT):50s} best: {best} = {row[best]:.2f}%')
        print('   ' + '  '.join(f'{k}:{v:.1f}' for k, v in row.items()))
        del m; torch.cuda.empty_cache()
