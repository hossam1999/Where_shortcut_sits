import glob, os, time
DPH = 0.22114145982227057; T0 = 1795992977.9
spend = (time.time() - T0) / 3600 * DPH + 21.5 * 0.0026
done = [os.path.basename(os.path.dirname(f)) for f in sorted(glob.glob('/workspace/runs/*/pldg__test_bias_0_1.json'))]
cur = None; sps = None; eta = ''
for d in sorted(glob.glob('/workspace/runs/pldg_*')):
    if os.path.exists(d + '/end'): continue
    t = [tuple(map(int, l.split())) for l in open(d + '/epoch_times.txt')] if os.path.exists(d + '/epoch_times.txt') else []
    v = [float(l.split('Val roc_auc: ')[1].split(' ')[0]) for l in open(d + '/out.txt') if l.startswith('Epoch')] if os.path.exists(d + '/out.txt') else []
    if not v: continue
    best = len(v) - 1 - v[::-1].index(max(v)); cur = (os.path.basename(d), len(v), max(v), best)
    if len(t) >= 3:
        w = t[-6:] if len(t) >= 7 else t[1:]; sps = (w[-1][0] - w[0][0]) / (w[-1][1] - w[0][1]) / 95
        left = min(101 - len(v), max(0, best + 22 - (len(v) - 1)))
        eta = f"; current run ends at the latest in {left * sps * 95 / 3600:.1f} h (≤ {left} more validations: 100 epochs, or patience 22 after best epoch {best})"
nb1 = sum(1 for x in done if x.startswith('pldg_bias1_'))
run = f"{cur[0]}, {cur[1]} validations, best val ROC-AUC {cur[2]:.4f} at epoch {cur[3]}" if cur else "none"
print(f"- runs done {len(done)} ({', '.join(done) or 'none'}); running: {run}" + (f"; **{sps:.2f} s/step** (incl. the per-epoch validation)" if sps else ""))
left_b1 = max(0, 5 - nb1 - (1 if cur and '_bias1_' in cur[0] else 0))
print(f"- spend so far **US${spend:.2f}** (US${DPH:.4f}/h since 22:56 UTC + bandwidth){eta}; bias-1 runs not yet started: {left_b1} (≤ 9.8 h, ≤ US$2.2 each)")
