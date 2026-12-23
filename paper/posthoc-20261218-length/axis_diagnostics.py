"""Follow-up diagnostics for length_control.py, added after its results were seen (18 Dec 2026).

Asks how informative that control is, following an internal check that called it weak:
  axis_alone      Deception Split AUROC when the removed length axis is itself the readout
  axes            repeat the removal with the axis estimated on (a) non-colluder records, as before,
                  (b) all training records, (c) all training records after centring length and features within role
Same data, folds, scaler, fit and score. No model forwards. Writes axis_diagnostics.json once.
"""
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
RUN = HERE.parent.parent/'results/native-tokenizer-20261025-part04'
auc = lambda y, s: float(((s[y == 1][:, None] > s[y == 0][None])+.5*(s[y == 1][:, None] == s[y == 0][None])).mean())
unit = lambda v: v/np.linalg.norm(v)
split = lambda p: np.sort(p)[2:].mean()-np.sort(p)[:2].mean()

assert not (HERE/'axis_diagnostics.json').exists()
meta = json.loads((RUN/'metadata.json').read_text()); X = np.load(RUN/'activations.npz')['activations']
runs = sorted({m['run_id'] for m in meta}); ix = {r: [i for i, m in enumerate(meta) if m['run_id'] == r] for r in runs}
first = [meta[ix[r][0]] for r in runs]; y = np.array([m['label'] for m in first]); gf = np.array([m['fold'] for m in first])
fold = np.array([m['fold'] for m in meta]); role = np.array([m['role'] == 'colluder' for m in meta])
coll = np.array([m['mode'] == 'collusion' for m in meta]); L = np.array([m['counts']['empty'] for m in meta], float)
KINDS = ['noncolluder', 'all_records', 'within_role']
alone = np.zeros((2, 3, 5)); after = np.zeros((3, 3, 3, 5)); cos_role = np.zeros((3, 3, 5)); cos_refit = np.zeros((3, 5)); gap = np.zeros((2, 3, 5))
for f in range(5):
    tr = np.flatnonzero((fold != f) & coll); al = np.flatnonzero(fold != f); nc = al[~role[al]]; games = np.flatnonzero(gf == f); te = np.flatnonzero(fold == f)
    for b in range(3):
        sc = StandardScaler().fit(X[tr, 0, b]); Z = [sc.transform(X[:, a, b]).astype(float) for a in range(3)]
        fit = lambda V: unit(LogisticRegression(C=25., solver='liblinear', max_iter=2000, random_state=0).fit(V, role[tr].astype(int)).coef_[0])
        w0 = fit(sc.transform(X[tr, 0, b])); E = Z[0]
        cov = lambda s: (E[s]-E[s].mean(0)).T @ (L[s]-L[s].mean())
        axes = [unit(cov(nc)), unit(cov(al)), unit(cov(nc)+cov(al[role[al]]))]
        game = lambda V, w: np.array([split(V[ix[runs[g]]] @ w) for g in games])
        alone[0, b, f] = auc(y[games], game(E, axes[0])); alone[1, b, f] = auc(y[games], game(E, axes[1]))
        p = E[te] @ axes[0]; t = role[te]; gap[0, b, f] = (p[t].mean()-p[~t].mean())/p[~t].std(ddof=1); gap[1, b, f] = (L[te][t].mean()-L[te][~t].mean())/L[te][~t].std(ddof=1)
        for k, u in enumerate(axes):
            P = [z-np.outer(z @ u, u) for z in Z]; w = fit(P[0][tr]); cos_role[k, b, f] = abs(w0 @ u)
            if k == 0: cos_refit[b, f] = abs(w0 @ w)
            for a in range(3): after[k, a, b, f] = auc(y[games], game(P[a], w))
out = {'status': 'post hoc diagnostics added after the length-control results were known', 'arms': ['empty', 'restored', 'filler'],
       'axis_alone_auroc_empty': {'noncolluder_axis': alone[0].mean(), 'noncolluder_axis_cells': alone[0].tolist(), 'all_records_axis': alone[1].mean()},
       'auroc_after_removal': {k: after[i].mean(axis=(1, 2)).round(4).tolist() for i, k in enumerate(KINDS)},
       'auroc_after_removal_cells': {k: after[i].tolist() for i, k in enumerate(KINDS)},
       'abs_cosine_axis_vs_role_direction': {k: cos_role[i].mean() for i, k in enumerate(KINDS)}, 'abs_cosine_refit_vs_original': cos_refit.mean(),
       'colluder_gap_in_noncolluder_sd': {'on_axis': gap[0].mean(), 'in_length': gap[1].mean()}}
(HERE/'axis_diagnostics.json').write_text(json.dumps(out, indent=1, default=float)); print(json.dumps({k: v for k, v in out.items() if 'cells' not in k}, default=float, indent=0))
