# Veri paketi (v9): results/paper7_step15 ... paper7_step30 altindaki tum JSON/CSV/TXT/LOG dosyalarini,
# weights/ ve data/ dizinlerinin listesini ve bir MANIFEST'i tek zip'e toplar, Drive'a ve /content'e yazar.
# Yaklasik sure: 1-2 dk (dosya sayisina bagli; GPU gerekmez).
import os, glob, json, zipfile, hashlib, time
ROOT = '/content/drive/MyDrive/Paper5_DNN_Neurosim'
RES = f'{ROOT}/results'
OUT_DRIVE = f'{ROOT}/paper7_all_results_v9.zip'
OUT_LOCAL = '/content/paper7_all_results_v9.zip'
steps = [f'paper7_step{k}' for k in range(15, 31)]
KEEP = ('.json', '.csv', '.txt', '.log', '.md', '.png', '.pdf')
files = []
for s in steps:
    d = f'{RES}/{s}'
    if not os.path.isdir(d):
        print('yok:', s); continue
    for p in sorted(glob.glob(f'{d}/**/*', recursive=True)):
        if os.path.isfile(p) and p.lower().endswith(KEEP) and os.path.getsize(p) < 50_000_000:
            files.append(p)
print(f'{len(files)} dosya toplanacak')
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()[:16]
manifest = {'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'root': ROOT, 'files': []}
for p in files:
    manifest['files'].append({'path': os.path.relpath(p, RES), 'bytes': os.path.getsize(p), 'sha256_16': sha(p)})
manifest['weights'] = sorted(os.path.relpath(p, ROOT) for p in glob.glob(f'{ROOT}/weights/**/*.pth', recursive=True))
manifest['data_dirs'] = sorted(os.path.relpath(p, ROOT) for p in glob.glob(f'{ROOT}/data/*') if os.path.isdir(p))
manifest['step_to_section'] = {
    'paper7_step15': 'Section 5.8 controls (residual-energy penalty), Series I',
    'paper7_step16': 'FFDNet hardware-aware run, Table 8 (Series I protocol)',
    'paper7_step17': 'ResNet-18 CIFAR-10 dose runs, Fig. 2 / Table 1 (Series I)',
    'paper7_step18': 'Seed repeats of the headline runs, Section 5.1',
    'paper7_step19': 'FFDNet output statistics (zero-image check), Section 3.2',
    'paper7_step20': 'BSD68 evaluation, Section 5.1',
    'paper7_step21': 'One-shot predictor on the scratch networks, Section 5.2',
    'paper7_step22': 'Dose curves R(sigma_w), Series II runs at 0.03-0.07, long KAIR runs; Fig. 3, Table 4, Table 6',
    'paper7_step23': 'DnCNN-15 / DnCNN-50 / ResNet-18 CIFAR-100 dose curves and runs; Tables 1, 4, 8',
    'paper7_step24': 'Phase-change (PCM) programming-noise model; Table 9, Section 5.7',
    'paper7_step25': 'Long runs (2000 steps) on DnCNN-15/50 at R=1.5/2.5/4, three seeds; Fig. 5, Table 6; step25b: 20-draw R stats',
    'paper7_step26': 'Rasch-style clipping comparison; Table 5, Section 5.3',
    'paper7_step27': 'Batch-size and batch-normalization controls (step27c); Fig. 6, Section 5.6',
    'paper7_step28': 'FFDNet R with zero-image trivial loss; Table 8',
    'paper7_step29': 'VGG-8 (no BN) CIFAR-10/100 dose curves, runs, 2000-step run, logit contraction; Fig. 2, Table 7',
    'paper7_step30': 'Hundred-draw R with bootstrap 95% CI for the KAIR checkpoints; Table 3',
}
with zipfile.ZipFile(OUT_LOCAL, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in files: z.write(p, os.path.relpath(p, RES))
    z.writestr('MANIFEST.json', json.dumps(manifest, indent=1))
import shutil; shutil.copy(OUT_LOCAL, OUT_DRIVE)
print('yazildi:', OUT_LOCAL, f'({os.path.getsize(OUT_LOCAL)/1e6:.1f} MB)'); print('Drive kopyasi:', OUT_DRIVE)
from google.colab import files as cf; cf.download(OUT_LOCAL)
