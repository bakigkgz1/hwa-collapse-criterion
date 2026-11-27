import json, glob, math, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

D = '/home/claude/p7data'
OUT = '/home/claude/figs_nc'; os.makedirs(OUT, exist_ok=True)
j = lambda p: json.load(open(os.path.join(D, p)))
C = dict(blue='#0072B2', orange='#E69F00', green='#009E73', red='#D55E00', purple='#CC79A7', grey='#7F7F7F', black='#222222')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'legend.frameon': False,
                     'axes.titlesize': 9, 'axes.labelsize': 8.5, 'figure.dpi': 300})
W1, W2 = 3.5, 7.2   # Elsevier single / double column (inches)

s21 = j('paper7_step21/step21_oneshot_predictor.json'); s22a = j('paper7_step22/step22a_R_vs_sigma.json')
s23a = j('paper7_step23/step23a_dncnn15_50.json'); s23b = j('paper7_step23/step23b_resnet_cifar100.json')
s24 = j('paper7_step24/step24.json'); s24b = j('paper7_step24/step24b_pcm_noise.json')
c22 = {os.path.basename(f)[8:-5]: j(f) for f in glob.glob(D + '/paper7_step22/step22c_*.json')}
d22 = {os.path.basename(f)[8:-5]: j(f) for f in glob.glob(D + '/paper7_step22/step22d_*.json')}
s29 = j('paper7_step29/step29_all.json'); s25 = j('paper7_step25/step25_runs.json'); s25b = j('paper7_step25/step25b_R_stats.json'); s28 = j('paper7_step28/step28_ffdnet_R.json')
s30 = j('paper7_step30/step30_R100.json')
def R20(sg, d):
    k = f'{d:.4f}'; return s30[str(sg)][k]['mean'] if k in s30[str(sg)] else s25b[str(sg)][k]['mean']
def SE20(sg, d):
    k = f'{d:.4f}'
    if k in s30[str(sg)]: lo, hi = s30[str(sg)][k]['ci95']; return (hi - lo) / 2
    return s25b[str(sg)][k]['std'] / math.sqrt(20)

# ---------------- Fig 1: R predicts the fraction of headroom lost ----------------
# (R, fraction lost, task, label, noise model)
pts = []
def den(R, A, Cd, floor, lab, nm='gauss', se=None): pts.append((R, (A - Cd) / (A - floor), 'den', lab, nm, se, A, floor, Cd))
def cls(R, A, Cd, chance, lab, nm='gauss', se=None): pts.append((R, (A - Cd) / (A - chance), 'cls', lab, nm, se, A, chance, Cd))
# sigma_w = 0.10 (paper tables)
den(0.71, 29.062, 27.425, 20.17, 'shallow-5'); den(0.47, 29.376, 28.015, 20.17, 'scratch-9'); den(0.55, 29.348, 27.855, 20.17, 'scratch-13')
den(0.49, 29.255, 27.996, 20.17, 'scratch-17'); den(1.45, 29.913, 26.451, 20.17, 'scratch-17+'); den(4.80, 30.092, 20.824, 20.17, 'tight')
den(R20(25, 0.10), 30.445, 20.345, 20.17, 'KAIR-25', se=SE20(25, 0.10))
SEED3 = {'KAIR@0.04': np.mean([26.447, 26.69, 26.53]), 'DnCNN-15@safe': np.mean([29.548, 28.65, 30.06]), 'DnCNN-50@safe': np.mean([20.801, 19.86, 19.64])}  # Table 4 runs, seeds 0/1/2
for nm, key, sg, dsafe in (('DnCNN-15', 'DnCNN-15', 15, 0.0274), ('DnCNN-50', 'DnCNN-50', 50, 0.0440)):
    r = s23a[key]; den(R20(sg, 0.10), r['A'], r['HWA']['0.100']['C_dig'], r['floor'], nm, se=SE20(sg, 0.10))
    k2 = [k for k in r['HWA'] if k != '0.100'][0]; den(R20(sg, dsafe), r['A'], SEED3[nm + '@safe'], r['floor'], nm + '@safe', se=SE20(sg, dsafe))  # three-seed mean (step31a)
# 400-step read-backs of the long runs (Table 5), mean of three training seeds
for (sg, d), A_, fl in (((15, 0.0329), 32.824, 24.609), ((15, 0.0378), 32.824, 24.609), ((50, 0.0509), 27.173, 14.151), ((50, 0.0551), 27.173, 14.151)):
    rs = [r for r in s25.values() if r['sigma'] == sg and abs(r['sigma_w'] - d) < 1e-6]
    c400 = np.mean([[c['C_dig'] for c in r['curve'] if c['step'] == 400][0] for r in rs]); den(R20(sg, d), A_, c400, fl, f'DnCNN-{sg}@{d:.3f}', se=SE20(sg, d))
# VGG-8 (plain CNN, no batch normalization), Series II, 400-step read-backs
for ds, ch in (('cifar10', 10.0), ('cifar100', 1.0)):
    v = s29[ds]
    for key, run in v['runs'].items():
        if key == 'control': continue
        SEEDS31C = {('cifar10', '0.10'): [88.61, 88.60], ('cifar10', '0.15'): [87.64, 87.70], ('cifar100', '0.05'): [63.30, 63.97], ('cifar100', '0.07'): [56.78, 58.56], ('cifar100', '0.10'): [45.74, 46.40], ('cifar100', '0.15'): [30.83, 30.68]}  # step31c seed repeats
        cd = float(np.mean([run['C_dig']] + SEEDS31C.get((ds, key), [])))
        cls(v['curve'][f"{run['sigma_w']:.2f}"]['mean'], v['A'], cd, ch, f'VGG8-{ds}@{key}', se=v['curve'][f"{run['sigma_w']:.2f}"]['std'] / math.sqrt(20))
# direct-image network: R saturates near 1.1 because both the trivial and the saturated output are bounded images
den(s28['R']['0.10']['mean'], 30.43, 5.47, 5.47, 'FFDNet', 'direct', se=s28['R']['0.10']['std'] / math.sqrt(20))
# dose points, KAIR & tight (22c), 2000-step 0.06/0.07
den(R20(25, 0.03), 30.402, c22['KAIR_s0.03']['C_dig'], 20.17, 'KAIR@0.03', se=SE20(25, 0.03)); den(R20(25, 0.04), 30.402, SEED3['KAIR@0.04'], 20.17, 'KAIR@0.04', se=SE20(25, 0.04))  # three-seed mean (step31a)
den(R20(25, 0.05), 30.402, c22['KAIR_s0.05']['C_dig'], 20.17, 'KAIR@0.05', se=SE20(25, 0.05)); den(0.74, 30.024, c22['tight_s0.07']['C_dig'], 20.17, 'tight@0.07')
den(R20(25, 0.06), 30.402, 20.301, 20.17, 'KAIR@0.06', se=SE20(25, 0.06)); den(R20(25, 0.07), 30.402, 20.301, 20.17, 'KAIR@0.07', se=SE20(25, 0.07))
# PCM-calibrated
den(s24b['kair']['R']['1.0'], 30.402, s24b['kair']['HWA_1.0']['C_dig'], 20.17, 'KAIR PCM×1', 'pcm'); den(s24b['kair']['R']['2.0'], 30.402, s24b['kair']['HWA_2.0']['C_dig'], 20.17, 'KAIR PCM×2', 'pcm')
# classifiers
cls(0.50, 95.05, 89.90, 10, 'CIFAR-10@0.10'); cls(2.53, 95.05, 48.18, 10, 'CIFAR-10@0.20'); cls(1.00, 95.05, float(np.mean([c22['ResNet_s0.135']['C_dig'], 87.77, 89.29])), 10, 'CIFAR-10@0.135'); cls(1.27, 95.05, c22['ResNet_s0.15']['C_dig'], 10, 'CIFAR-10@0.15')  # CIFAR-10@0.135 is the three-seed mean (step31b)
cls(s23b['R']['0.10'], 78.04, 59.28, 1, 'CIFAR-100@0.10'); cls(s23b['R']['0.20'], 78.04, 5.63, 1, 'CIFAR-100@0.20'); cls(s23b['R']['0.05'], 78.04, 64.83, 1, 'CIFAR-100@0.05')
cls(s24b['resnet10']['R']['1.0'], 95.05, s24b['resnet10']['HWA_1.0']['C_dig'], 10, 'CIFAR-10 PCM×1', 'pcm')
json.dump(pts, open(OUT + '/fig1_points.json', 'w'), indent=1)

fig, ax = plt.subplots(figsize=(W2, 3.9))
ax.axvline(1.0, color=C['grey'], lw=0.6, ls='--', zorder=0); ax.axvline(4.0, color=C['grey'], lw=0.6, ls=':', zorder=0)
for R, y, task, lab, nm, se, *_ in pts:
    mk = 'o' if task == 'den' else 's'; col = C['blue'] if task == 'den' else C['orange']
    if nm == 'pcm': col = C['green']
    if nm == 'direct': mk = '^'; col = C['purple']
    if lab.startswith('VGG8'): mk = 'D'; col = C['red']
    if se: ax.errorbar(R, y, xerr=se, fmt='none', ecolor=col, elinewidth=0.6, capsize=1.2, zorder=2)
    ax.scatter(R, y, marker=mk, s=22, facecolor=col, edgecolor='white', linewidth=0.6, zorder=3)
    if nm == 'direct': ax.annotate('', xy=(R * 1.8, y), xytext=(R, y), arrowprops=dict(arrowstyle='-|>', color=C['purple'], lw=0.8))
ax.set_xscale('log'); ax.set_xlim(0.06, 400); ax.set_ylim(-0.03, 1.08)
ax.set_xlabel('R  =  noisy-pass loss / trivial-solution loss'); ax.set_ylabel('headroom lost after 400 HWA steps')
ax.text(0.93, 1.02, 'R = 1', ha='right', va='bottom', fontsize=7, color=C['grey']); ax.text(4.3, 1.02, 'R = 4', ha='left', va='bottom', fontsize=7, color=C['grey'])
ann = {'KAIR-25': (0.6, 0.035), 'CIFAR-100@0.20': (1.3, -0.06), 'KAIR PCM×1': (1.2, 0.0), 'CIFAR-10@0.20': (1.2, -0.02), 'DnCNN-15': (0.5, 0.035), 'FFDNet': (0.28, -0.03), 'CIFAR-10@0.10': (0.35, -0.075), 'tight': (1.2, -0.13), 'VGG8-cifar10@0.15': (0.45, -0.055), 'VGG8-cifar100@0.15': (1.2, 0.0), 'VGG8-cifar100@0.10': (1.2, 0.0), 'DnCNN-50@0.055': (0.35, -0.07), 'scratch-17+': (1.25, -0.02)}
for R, y, task, lab, nm, se, *_ in pts:
    if lab in ann:
        dx, dy = ann[lab]; ax.annotate(lab.replace('VGG8-cifar', 'VGG-8 CIFAR-').replace('@', ' σw='), (R, y), xytext=(R * dx, y + dy), fontsize=6.2, color=C['black'])
h = [Line2D([], [], marker='o', ls='', color=C['blue'], label='residual denoiser, Gaussian'), Line2D([], [], marker='s', ls='', color=C['orange'], label='ResNet-18 classifier, Gaussian'), Line2D([], [], marker='D', ls='', color=C['red'], label='VGG-8 classifier (no BN), Gaussian'),
     Line2D([], [], marker='^', ls='', color=C['purple'], label='direct-image denoiser (R saturates, see 5.5)'), Line2D([], [], marker='o', ls='', color=C['green'], label='PCM programming noise')]
ax.legend(handles=h, loc='center right', bbox_to_anchor=(1.0, 0.42), fontsize=6.3, handletextpad=0.2)
fig.tight_layout(); fig.savefig(OUT + '/Fig3_R_predicts.png'); plt.close(fig)

# ---------------- Fig 2: R(sigma_w) curves ----------------
fig, ax = plt.subplots(figsize=(W1, 4.0))
doses = [0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20]
series = [('KAIR DnCNN-25 ($w_{max}$ 1.45)', s22a['KAIR-DnCNN-S'], C['blue'], '-'), ('scratch-tight (0.95)', s22a['scratch-tight(step11)'], C['red'], '-'),
          ('scratch-17+ (0.50)', s22a['scratch-long(step9)'], C['green'], '-'), ('scratch-17 (0.42)', s22a['scratch-17(step8)'], C['black'], '-'),
          ('ResNet-18 / CIFAR-10 (0.53)', s22a['ResNet18-CIFAR10'], C['orange'], '-')]
for lab, r, col, ls in series:
    Rv = [r[f'{d:.2f}']['R'] for d in doses]; Re = [r[f'{d:.2f}']['std'] / r['trivial'] for d in doses]
    ax.errorbar(doses, Rv, yerr=Re, ls=ls, color=col, lw=1.3, marker='o', ms=2.5, capsize=1.5, elinewidth=0.7, label=lab)
d2 = [0.02, 0.03, 0.05, 0.07, 0.10, 0.15, 0.20]
ax.plot(d2, [s23a['DnCNN-15']['R'][f'{d:.2f}'] for d in d2], color=C['purple'], lw=1.3, marker='o', ms=2.5, label='KAIR DnCNN-15 (2.72)')
ax.plot(d2, [s23a['DnCNN-50']['R'][f'{d:.2f}'] for d in d2], color=C['grey'], lw=1.3, marker='o', ms=2.5, label='KAIR DnCNN-50 (2.50)')
for sg, col in ((15, C['purple']), (25, C['blue']), (50, C['grey'])):
    dd = sorted(float(k) for k in s30[str(sg)]); ax.plot(dd, [s30[str(sg)][f'{d:.4f}']['mean'] for d in dd], ls='none', marker='D', ms=3.2, mfc='white', mec=col, mew=0.9, zorder=4)
ax.plot([], [], ls='none', marker='D', ms=3.2, mfc='white', mec=C['black'], mew=0.9, label='hundred-draw means (Tables 1, 4, 5)')
d3 = [0.03, 0.05, 0.07, 0.10, 0.15, 0.20]
ax.plot(d3, [s23b['R'][f'{d:.2f}'] for d in d3], color=C['orange'], ls='--', lw=1.3, marker='s', ms=2.5, label='ResNet-18 / CIFAR-100 (0.65)')
for ds, col, lab in (('cifar10', C['red'], 'VGG-8 / CIFAR-10 (1.49)'), ('cifar100', C['red'], 'VGG-8 / CIFAR-100 (2.12)')):
    dd = sorted(float(k) for k in s29[ds]['curve']); ax.errorbar(dd, [s29[ds]['curve'][f'{d:.2f}']['mean'] for d in dd], yerr=[s29[ds]['curve'][f'{d:.2f}']['std'] for d in dd], color=col, ls='-' if ds == 'cifar10' else '--', lw=1.3, marker='D', ms=2.5, capsize=1.5, elinewidth=0.7, label=lab)
ax.text(0.103, 0.09, 'toolkit dose', fontsize=6, color=C['grey'], rotation=90, va='bottom')
ax.axhline(1, color=C['grey'], lw=0.6, ls='--'); ax.axvline(0.10, color=C['grey'], lw=0.6, ls=':')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('injected weight-noise scale $σ_w$ (relative to $w_{max}$)'); ax.set_ylabel('R')
ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2]); ax.set_xticklabels(['0.01', '0.02', '0.05', '0.1', '0.2'])

hh, ll = ax.get_legend_handles_labels(); order = [5, 0, 1, 6, 10, 2, 8, 9, 3, 4, 7]
ax.legend([hh[i] for i in order], [ll[i] for i in order], fontsize=6, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.24), handlelength=2.4, columnspacing=1.0)
fig.tight_layout(); fig.savefig(OUT + '/Fig5_R_vs_sigma.png'); plt.close(fig)

# ---------------- Fig 4: dwell time at the identity, three checkpoints ----------------
FLOOR = {15: 24.609, 25: 20.172, 50: 14.151}; CEIL = {15: 32.824, 25: 30.40, 50: 27.173}
def escape(curve, fl, tol=1.5):
    hit = [c['step'] for c in curve if c['C_dig'] <= fl + tol]
    if not hit: return None
    later = [c['step'] for c in curve if c['step'] > hit[0] and c['C_dig'] > fl + tol]
    return later[0] if later else None
fig, axs = plt.subplots(1, 2, figsize=(W2, 3.0), gridspec_kw=dict(width_ratios=[1.45, 1]))
ckcol = {15: C['orange'], 25: C['blue'], 50: C['green']}; lss = ['-', '--', ':', '-.']
groups = {}
for r in s25.values(): groups.setdefault((r['sigma'], r['sigma_w']), []).append(r)
kair = [(0.03, c22['KAIR_s0.03']), (0.05, d22['KAIR_long_s0.05']), (0.06, d22['KAIR_long_s0.06']), (0.10, d22['KAIR_long_s0.10'])]
series = []
for (sg, d), rs in sorted(groups.items()):
    steps = [c['step'] for c in rs[0]['curve']]; frac = np.mean([[(c['C_dig'] - FLOOR[sg]) / (CEIL[sg] - FLOOR[sg]) for c in r['curve']] for r in rs], axis=0)
    series.append((sg, d, R20(sg, d), steps, frac))
for d, r in kair:
    series.append((25, d, R20(25, d), [c['step'] for c in r['curve']], [(c['C_dig'] - FLOOR[25]) / (CEIL[25] - FLOOR[25]) for c in r['curve']]))
per = {}
for sg, d, R, st, fr in series:
    k = per.setdefault(sg, 0); axs[0].plot(st, fr, color=ckcol[sg], ls=lss[k], lw=1.2, label=f'DnCNN-{sg}, R = {R:.2f}' if R < 1 else f'DnCNN-{sg}, R = {R:.1f}'); per[sg] = k + 1
axs[0].set_xscale('log'); axs[0].set_xlim(1, 2200); axs[0].set_ylim(-0.03, 1.03); axs[0].set_xlabel('HWA step')
axs[0].set_ylabel('fraction of headroom kept\n(1 minus the loss of Fig. 3)')
axs[0].axhline(0, color=C['grey'], lw=0.6, ls='--'); axs[0].text(1.2, 0.02, 'identity floor', fontsize=6.5, color=C['grey'])
axs[0].legend(fontsize=6.2, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.22), handlelength=2.2, columnspacing=0.9)
axs[0].set_title('(a) read-back along 2000 steps', loc='left', fontsize=8)
# (b) escape step vs R
for (sg, d), rs in sorted(groups.items()):
    R = R20(sg, d); se = SE20(sg, d)
    for kk, r in enumerate(rs):
        e = escape(r['curve'], FLOOR[sg]); axs[1].errorbar(R * (1 + 0.04 * (kk - 1)), e, xerr=se if kk == 1 else None, fmt='o', ms=4, color=ckcol[sg], elinewidth=0.6, capsize=1.2)
for d, r in [(0.05, d22['KAIR_long_s0.05']), (0.06, d22['KAIR_long_s0.06']), (0.07, d22['KAIR_long_s0.07']), (0.10, d22['KAIR_long_s0.10'])]:
    R = R20(25, d); e = escape(r['curve'], FLOOR[25]); se = SE20(25, d)
    axs[1].errorbar(R, 2000 if e is None else e, xerr=se, fmt='none', ecolor=ckcol[25], elinewidth=0.6, capsize=1.2)
    if e is None: axs[1].annotate('', xy=(R, 3200), xytext=(R, 2000), arrowprops=dict(arrowstyle='-|>', color=ckcol[25], lw=1.0)); axs[1].plot(R, 2000, 's', ms=4, color=ckcol[25])
    else: axs[1].plot(R, e, 's', ms=4, color=ckcol[25])
axs[1].set_xscale('log'); axs[1].set_yscale('log'); axs[1].set_xlim(0.8, 40); axs[1].set_ylim(50, 4000)
axs[1].set_xlabel('R (mean of 100 noise draws, bar = 95% CI)'); axs[1].set_ylabel('escape step')
axs[1].axhline(2000, color=C['grey'], lw=0.6, ls=':'); axs[1].text(8, 2150, 'run length', fontsize=6.5, color=C['grey'])
axs[1].axhline(400, color=C['grey'], lw=0.6, ls='--'); axs[1].text(8, 430, '400-step budget', fontsize=6.5, color=C['grey'])
h = [Line2D([], [], marker='o', ls='', color=ckcol[15], label='DnCNN-15'), Line2D([], [], marker='s', ls='', color=ckcol[25], label='KAIR DnCNN-25'), Line2D([], [], marker='o', ls='', color=ckcol[50], label='DnCNN-50')]
axs[1].legend(handles=h, fontsize=6.3, loc='lower right'); axs[1].set_title('(b) escape step against R', loc='left', fontsize=8)
fig.tight_layout(); fig.savefig(OUT + '/Fig7_transient_absorbing.png'); plt.close(fig)

# ---------------- Fig 4: sigma_safe validation ----------------
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.6), gridspec_kw=dict(width_ratios=[3, 1.6]))
S3 = {'KAIR-25': [c22['KAIR_s0.04']['C_dig'], 26.69, 26.53], 'DnCNN-15': [s23a['DnCNN-15']['HWA']['0.028']['C_dig'], 28.65, 30.06], 'DnCNN-50': [s23a['DnCNN-50']['HWA']['0.044']['C_dig'], 19.86, 19.64],
      'ResNet-10': [c22['ResNet_s0.135']['C_dig'], 87.77, 89.29], 'ResNet-100': [s23b['HWA']['0.130']['C_dig'], 47.43, 48.66]}   # seed 0 + step31 seeds 1, 2
dn = [('KAIR-25', 30.402, 20.345, S3['KAIR-25'], 20.17, '0.04 (R=0.7)'),
      ('scratch-tight', 30.024, 20.824, [c22['tight_s0.07']['C_dig']], 20.17, '0.07 (R=0.74)'),
      ('DnCNN-15', s23a['DnCNN-15']['A'], s23a['DnCNN-15']['HWA']['0.100']['C_dig'], S3['DnCNN-15'], s23a['DnCNN-15']['floor'], '0.028 (R=2.8)'),
      ('DnCNN-50', s23a['DnCNN-50']['A'], s23a['DnCNN-50']['HWA']['0.100']['C_dig'], S3['DnCNN-50'], s23a['DnCNN-50']['floor'], '0.044 (R=1.1)')]
x = np.arange(len(dn)); w = 0.26
ax = axs[0]
ax.bar(x - w, [d[1] for d in dn], w, color=C['grey'], label='digital ceiling A')
ax.bar(x, [d[2] for d in dn], w, color=C['red'], label='HWA at $σ_w$ = 0.10 (toolkit example)')
mn = [float(np.mean(d[3])) for d in dn]
ax.bar(x + w, mn, w, color=C['green'], yerr=[[mn[i] - min(d[3]) for i, d in enumerate(dn)], [max(d[3]) - mn[i] for i, d in enumerate(dn)]], capsize=2, error_kw={'lw': 0.7}, label='HWA at the run dose nearest $σ_{safe}$')
for i, d in enumerate(dn):
    ax.hlines(d[4], i - 1.5 * w, i + 1.5 * w, color=C['black'], lw=0.9, ls='--'); ax.text(i + w, max(d[3]) + 0.4, f'{d[5]}', ha='center', fontsize=5.8)
ax.set_xticks(x); ax.set_xticklabels([d[0] for d in dn]); ax.set_ylabel('$C_{dig}$ PSNR (dB)'); ax.set_ylim(12, 38)
ax.plot([], [], color=C['black'], ls='--', lw=0.9, label='identity floor'); ax.legend(fontsize=6.3, loc='upper right', ncol=2)
ax.set_title('(a) residual denoisers', loc='left')
ax = axs[1]
cl = [('ResNet-18\nCIFAR-10', 95.05, 89.90, S3['ResNet-10'], '0.135'), ('ResNet-18\nCIFAR-100', 78.04, 59.28, S3['ResNet-100'], '0.130')]
x = np.arange(2)
mc = [float(np.mean(c[3])) for c in cl]
ax.bar(x - w, [c[1] for c in cl], w, color=C['grey']); ax.bar(x, [c[2] for c in cl], w, color=C['red']); ax.bar(x + w, mc, w, color=C['green'], yerr=[[mc[i] - min(c[3]) for i, c in enumerate(cl)], [max(c[3]) - mc[i] for i, c in enumerate(cl)]], capsize=2, error_kw={'lw': 0.7})
for i, c in enumerate(cl): ax.text(i + w, max(c[3]) + 1.2, f'{c[4]} (R=1.0)', ha='center', fontsize=5.8)
ax.set_xticks(x); ax.set_xticklabels([c[0] for c in cl]); ax.set_ylabel('$C_{dig}$ top-1 (%)'); ax.set_ylim(0, 105); ax.set_title('(b) classifiers', loc='left')
fig.tight_layout(); fig.savefig(OUT + '/Fig6_sigma_safe.png'); plt.close(fig)

# ---------------- Fig 5: gain decomposition + recipe controls ----------------
s27 = j('paper7_step27/step27c_summary.json')
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.7), gridspec_kw=dict(width_ratios=[1, 1.15]))
ax = axs[0]
groups = [('CIFAR-10', [('B naive', 81.78), ('σw=0, 400', s24['cifar10_sigma0']['C']), ('σw=0.10, 400', s24['resnet10_gauss_0.1']['C'])]),
          ('CIFAR-100', [('B naive', 50.09), ('σw=0, 400', s23b['controls']['s0.00_400']['C']), ('σw=0.10, 400', s23b['HWA']['0.100']['C']), ('σw=0.10, 2000', s23b['controls']['s0.10_2000']['C'])])]
cols = [C['grey'], C['blue'], C['orange'], C['purple']]
xpos = 0; ticks = []; labels = []
for gname, items in groups:
    for k, (lab, v) in enumerate(items):
        ax.bar(xpos, v, 0.8, color=cols[k]); ax.text(xpos, v + 1, f'{v:.1f}', ha='center', fontsize=6.3); ticks.append(xpos); labels.append(lab); xpos += 1
    xpos += 0.8
ax.set_xticks(ticks); ax.set_xticklabels(labels, rotation=35, ha='right', fontsize=6.5); ax.set_ylabel('analog-arm top-1 C (%)'); ax.set_ylim(0, 105)
ax.text(0.6, 98, 'CIFAR-10 (A = 95.05)', fontsize=6.5); ax.text(4.2, 98, 'CIFAR-100 (A = 78.04)', fontsize=6.5)
ax.set_title('(a) what the recipe recovers (analog arm)', loc='left', fontsize=8)
ax = axs[1]
arms = [('bntrain_b8', 'BN train, batch 8\n(the recipe)'), ('bnfrozen_b8', 'BN frozen, batch 8'), ('bntrain_b64', 'BN train, batch 64')]
xpos = 0; ticks = []; labels = []
for ds, A in [('cifar10', 95.05), ('cifar100', 78.04)]:
    x0 = xpos
    for arm, lab in arms:
        v0 = s27[f'{ds}_{arm}_s0.00']['C_dig']; v1 = s27[f'{ds}_{arm}_s0.10']['C_dig']
        SEEDS31 = {('cifar10', 'bnfrozen_b8'): [81.43, 80.37], ('cifar100', 'bnfrozen_b8'): [24.89, 7.65]}   # step31b seed repeats of the frozen-BN arm at 0.10
        if (ds, arm) in SEEDS31:
            vals = [v1] + SEEDS31[(ds, arm)]; v1 = float(np.mean(vals))
            ax.bar(xpos + 0.2, v1, 0.4, color=C['orange'], yerr=[[v1 - min(vals)], [max(vals) - v1]], capsize=2, error_kw={'lw': 0.7}); ax.bar(xpos - 0.2, v0, 0.4, color=C['blue']); top1 = max(vals)
        else:
            ax.bar(xpos - 0.2, v0, 0.4, color=C['blue']); ax.bar(xpos + 0.2, v1, 0.4, color=C['orange']); top1 = v1
        ax.text(xpos - 0.2, v0 + 1, f'{v0:.1f}', ha='center', fontsize=5.5, rotation=90, va='bottom'); ax.text(xpos + 0.2, top1 + 1, f'{v1:.1f}', ha='center', fontsize=5.5, rotation=90, va='bottom')
        ticks.append(xpos); labels.append(lab); xpos += 1
    ax.hlines(A, x0 - 0.5, xpos - 0.5, color=C['grey'], lw=0.7, ls=':'); ax.text(x0 - 0.45, A + 13, f'{"CIFAR-10" if ds == "cifar10" else "CIFAR-100"}, A = {A:.2f} (dotted)', fontsize=6.3, color=C['grey'])
    xpos += 0.6
ax.set_xticks(ticks); ax.set_xticklabels(labels, rotation=35, ha='right', fontsize=6.3); ax.set_ylabel('digital read-back $C_{dig}$ (%)'); ax.set_ylim(0, 124)
ax.legend(handles=[Line2D([], [], marker='s', ls='', color=C['blue'], label='σw = 0'), Line2D([], [], marker='s', ls='', color=C['orange'], label='σw = 0.10')], fontsize=6.5, loc='upper right', bbox_to_anchor=(1.0, 1.02), ncol=1)
ax.set_title('(b) optimizer cost against noise cost, three recipes', loc='left', fontsize=8)
fig.tight_layout(); fig.savefig(OUT + '/Fig9_gain_decomposition.png'); plt.close(fig)

print('done', sorted(os.listdir(OUT)))

# ---------------- Fig: threshold sweep ----------------
from scipy.stats import beta as _beta
pts_all = json.load(open(OUT + '/fig1_points.json')); labs = json.load(open(OUT + '/objective_collapse_labels.json'))['runs']
Rp = np.array([p[0] for p in pts_all]); lostp = np.array([p[1] for p in pts_all]); deg = lostp >= 0.5
Ro = np.array([r['R'] for r in labs]); sus = np.array([r['sustained_at_400'] for r in labs])
ths = np.logspace(-1, 2, 300)
def sweep(R, y):
    se = [((R > t) & y).sum() / y.sum() for t in ths]; sp = [((R <= t) & ~y).sum() / (~y).sum() for t in ths]; return np.array(se), np.array(sp)
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.5), sharey=True)
for ax, (R, y, title) in zip(axs, [(Rp, deg, '(a) degradation: at least half the headroom lost (38 runs)'), (Ro, sus, '(b) sustained collapse of the objective (55 runs)')]):
    se, sp = sweep(R, y)
    ax.plot(ths, se, color=C['red'], lw=1.4, label='sensitivity of the rule R > t'); ax.plot(ths, sp, color=C['blue'], lw=1.4, label='specificity')
    ax.axvline(1.0, color=C['grey'], lw=0.6, ls='--'); ax.axvline(4.0, color=C['grey'], lw=0.6, ls=':')
    ax.set_xscale('log'); ax.set_xlabel('threshold t on R'); ax.set_ylim(0, 1.05); ax.set_title(title, loc='left', fontsize=8)
    ax.text(1.0, 1.02, 't = 1', fontsize=6.5, color=C['grey'], ha='center'); ax.text(4.0, 1.02, 't = 4', fontsize=6.5, color=C['grey'], ha='center')
axs[0].set_ylabel('fraction'); axs[0].legend(fontsize=6.8, loc='lower left')
fig.tight_layout(); fig.savefig(OUT + '/Fig4_threshold_sweep.png'); plt.close(fig)

# ---------------- Fig: logged loss trajectories ----------------
L25 = (25 / 255) ** 2
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.6))
ax = axs[0]
series = [('0.03', 0.418, c22['KAIR_s0.03']['curve']), ('0.04', 0.701, c22['KAIR_s0.04']['curve']), ('0.05', 1.141, c22['KAIR_s0.05']['curve']),
          ('0.06', 2.064, d22['KAIR_long_s0.06']['curve']), ('0.07', 4.792, d22['KAIR_long_s0.07']['curve']), ('0.10', 24.585, d22['KAIR_long_s0.10']['curve'])]
cols = [C['blue'], C['green'], C['orange'], C['purple'], C['red'], C['black']]
for (d, R, cv), col in zip(series, cols):
    st = [p['step'] for p in cv if p['step'] <= 400]; lo = [p['loss'] / L25 for p in cv if p['step'] <= 400]
    ax.plot(st, lo, color=col, lw=1.2, marker='o', ms=2.2, label=f'σw = {d}, R = {R:.2g}')
ax.axhline(1.0, color=C['grey'], lw=0.8, ls='--'); ax.text(405, 1.0, 'L_triv', fontsize=6.5, color=C['grey'], va='center')
ax.set_yscale('log'); ax.set_xlabel('HWA step'); ax.set_ylabel('logged training loss / $L_{triv}$'); ax.set_title('(a) KAIR DnCNN-25, six doses', loc='left')
ax.legend(fontsize=6.3, loc='upper right', ncol=2)
ax = axs[1]
vg = {'0.05 (R = 0.76)': [[2.830,2.903,3.395,2.789,1.065,3.409,2.504,1.725],[3.646,2.948,2.979,3.260,2.822,2.477,3.888,3.024]],
      '0.07 (R = 1.7)': [[4.586,4.560,4.491,4.038,4.819,4.616,4.663,3.768],[5.850,4.716,5.148,4.813,4.372,4.366,4.845,3.795]],
      '0.10 (R = 6.6)': [[17.431,8.272,6.906,4.978,4.715,4.941,4.704,4.587],[16.995,11.304,5.640,5.130,5.403,4.809,4.604,4.912]],
      '0.15 (R = 101)': [[271.862,113.872,62.634,21.387,13.336,6.062,18.742,8.934],[200.670,176.342,59.801,38.118,25.905,9.928,5.167,8.849]]}
steps = list(range(50, 401, 50)); LN100 = math.log(100)
for (lab, runs), col in zip(vg.items(), [C['blue'], C['orange'], C['red'], C['black']]):
    for i, v in enumerate(runs): ax.plot(steps, np.array(v) / LN100, color=col, lw=1.1, marker='o', ms=2.2, alpha=0.9, label=f'σw = {lab}' if i == 0 else None)
ax.axhline(1.0, color=C['grey'], lw=0.8, ls='--'); ax.text(405, 1.0, 'ln K', fontsize=6.5, color=C['grey'], va='center')
ax.set_yscale('log'); ax.set_xlabel('HWA step'); ax.set_ylabel('logged training loss / ln K'); ax.set_title('(b) VGG-8 CIFAR-100, two seeds per dose', loc='left')
ax.legend(fontsize=6.3, loc='upper right')
fig.tight_layout(); fig.savefig(OUT + '/Fig8_loss_trajectories.png'); plt.close(fig)
print('extra figs ok')

# ---------------- Fig: image panel (step32) ----------------
try:
    pz = np.load(D + '/paper7_step32/step32_panel.npz'); st32 = j('paper7_step32/step32_stats.json')
    keys = [('clean', 'clean'), ('noisy', 'noisy input, σ = 25'), ('digital', 'digital DnCNN-25'), ('toolkit_0.10', 'after HWA at σw = 0.10\n(toolkit example)'), ('safe_0.04', 'after HWA at σw = 0.04\n(σsafe, R = 0.7)'), ('clip2.5_0.10', 'after HWA at σw = 0.10\nwith clipping (α = 2.5)')]
    fig, axs = plt.subplots(2, 6, figsize=(W2, 2.95), gridspec_kw=dict(height_ratios=[1, 1], hspace=0.02, wspace=0.04))
    clean = pz['clean']; y0, y1, x0, x1 = 60, 156, 80, 176   # zoomed crop (96 px)
    for i, (k, lab) in enumerate(keys):
        im = np.clip(pz[k], 0, 1); axs[0, i].imshow(im, cmap='gray', vmin=0, vmax=1, interpolation='nearest'); axs[1, i].imshow(im[y0:y1, x0:x1], cmap='gray', vmin=0, vmax=1, interpolation='nearest')
        axs[0, i].add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=C['orange'], lw=0.8))
        p = st32.get(k, {}).get('psnr_img'); t = lab + (f'\n{p:.2f} dB' if p is not None else '')
        axs[0, i].set_title(t, fontsize=6.4, pad=2)
        for ax in axs[:, i]: ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
    fig.text(0.5, 0.005, f"Set12 image 7, PSNR per image; Set12 means: digital {st32['digital']['psnr_set12']:.2f} dB, toolkit dose {st32['toolkit_0.10']['psnr_set12']:.2f} dB (identity floor {st32['floor_set12']:.2f}), σsafe {st32['safe_0.04']['psnr_set12']:.2f} dB, clipping {st32['clip2.5_0.10']['psnr_set12']:.2f} dB", ha='center', fontsize=6.2, color=C['grey'])
    fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.05)
    fig.savefig(OUT + '/Fig2_image_panel.png'); plt.close(fig); print('image panel ok')
except FileNotFoundError as e:
    print('no step32 data', e)
