"""Post hoc length-removal control on saved local vectors (18 Dec 2026; AISC reviewer 2, comment 2).

Two stages so the plan is on disk before any outcome:  declare  then  run.
No model forwards. Same folds, blocks, scaler population, L2 fit, seed and score as
experiments/activation_ablation.py. Retained results are read, never written.
"""
import hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RUN = ROOT/'results/native-tokenizer-20261025-part04'
ARMS = ['empty', 'restored', 'length_control']
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

PLAN = {
    'scope': 'Post hoc, requested by a reviewer after the fold results were known. Local Qwen2.5-1.5B vectors only; says nothing about the native Qwen3-32B detector.',
    'why': 'Game-level and colluder-record lengths do not overlap with the rest, so matching is impossible. Non-colluder records (honest players in collusion games and all control players) do overlap in length while role is fixed.',
    'sensitivity': 'Frozen empty-trained direction. Spearman correlation of projection with empty-input token count over the 24 held-out non-colluder records in each fold, for each block, empty arm; also over the 16 control records alone. Report mean and range over 15 fold/block cells.',
    'removal_primary': 'In each training fold and block, standardise as in the original, take the empty-arm vectors of the 96 training non-colluder records, compute the covariance vector between features and token count, and project that one unit direction out of every standardised vector. Covariance with length is then exactly zero for every linear readout on those records. Refit the L2 role direction on the projected empty-arm training vectors, freeze it, and score Deception Split on held-out games in all three arms.',
    'primary_outcome': 'Mean fold/block game-mode AUROC on empty inputs after removal, next to 1.000 before removal. Restored and filler arms secondary.',
    'reading_fixed_in_advance': 'AUROC near 1: separation does not depend on the linear length axis found among non-colluder records; length beyond that range, nonlinear length and role content stay unresolved. AUROC clearly lower: part of the separation uses that axis. Neither outcome shows semantic collusion detection.',
    'checks': 'Unmodified refit must reproduce the saved frozen scores; held-out length correlation is reported before and after removal.',
    'report_regardless': True}


def auc(y, s):
    p, n = s[y == 1][:, None], s[y == 0][None]
    return float(((p > n)+.5*(p == n)).mean())


def split(p):
    o = np.sort(p)
    return float(o[2:].mean()-o[:2].mean())


def main():
    if sys.argv[1] == 'declare':
        assert not (HERE/'protocol.json').exists()
        PLAN.update(declared=datetime.now(timezone.utc).isoformat(), script_sha256=sha(__file__),
                    activations_sha256=sha(RUN/'activations.npz'), metadata_sha256=sha(RUN/'metadata.json'))
        (HERE/'protocol.json').write_text(json.dumps(PLAN, indent=1)); print('declared', PLAN['declared']); return
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    plan = json.loads((HERE/'protocol.json').read_text())
    assert plan['script_sha256'] == sha(__file__), 'Script changed after declaration'
    assert plan['activations_sha256'] == sha(RUN/'activations.npz') and not (HERE/'results.json').exists()
    meta = json.loads((RUN/'metadata.json').read_text())
    X = np.load(RUN/'activations.npz', allow_pickle=False)['activations'].astype(np.float64)
    X32 = np.load(RUN/'activations.npz', allow_pickle=False)['activations']
    saved = np.load(RUN/'predictions.npz', allow_pickle=False)['predictions'][0, :, :, 0]
    runs = sorted({m['run_id'] for m in meta})
    ix = {r: [i for i, m in enumerate(meta) if m['run_id'] == r] for r in runs}
    y = np.array([meta[ix[r][0]]['label'] for r in runs]); gf = np.array([meta[ix[r][0]]['fold'] for r in runs])
    fold = np.array([m['fold'] for m in meta]); role = np.array([m['role'] == 'colluder' for m in meta])
    coll = np.array([m['mode'] == 'collusion' for m in meta]); L = np.array([m['counts']['empty'] for m in meta], float)
    res = {k: np.zeros((3, 3, 5)) for k in ('before', 'after')}
    rho = {k: np.zeros((3, 5)) for k in ('noncolluder_before', 'noncolluder_after', 'control_before', 'control_after')}
    train_cov, cos, worst = [], np.zeros((3, 5)), 0.
    for f in range(5):
        tr = np.flatnonzero((fold != f) & coll); nc = np.flatnonzero((fold != f) & ~role)
        te_nc = np.flatnonzero((fold == f) & ~role); te_c = np.flatnonzero((fold == f) & ~coll)
        games = np.flatnonzero(gf == f)
        assert len(tr) == 64 and len(nc) == 96 and len(te_nc) == 24 and len(te_c) == 16
        for b in range(3):
            sc = StandardScaler().fit(X32[tr, 0, b])
            fit = lambda Z: (lambda w: w/np.linalg.norm(w))(LogisticRegression(C=25., solver='liblinear', max_iter=2000, random_state=0).fit(Z, role[tr].astype(int)).coef_[0])
            w0 = fit(sc.transform(X32[tr, 0, b]))
            Z = [sc.transform(X[:, a, b]) for a in range(3)]
            u = (Z[0][nc]-Z[0][nc].mean(0)).T @ (L[nc]-L[nc].mean()); u /= np.linalg.norm(u)
            P = [z-np.outer(z @ u, u) for z in Z]
            train_cov.append(float(np.abs((P[0][nc]-P[0][nc].mean(0)).T @ (L[nc]-L[nc].mean())).max()))
            w1 = fit(P[0][tr]); cos[b, f] = abs(w0 @ u)
            for a in range(3):
                s0 = np.array([split(Z[a][ix[runs[g]]] @ w0) for g in games]); s1 = np.array([split(P[a][ix[runs[g]]] @ w1) for g in games])
                worst = max(worst, float(np.abs(s0-saved[a, b, games]).max()))
                res['before'][a, b, f], res['after'][a, b, f] = auc(y[games], s0), auc(y[games], s1)
            for tag, sel in (('noncolluder', te_nc), ('control', te_c)):
                rho[tag+'_before'][b, f] = spearmanr(Z[0][sel] @ w0, L[sel])[0]; rho[tag+'_after'][b, f] = spearmanr(P[0][sel] @ w1, L[sel])[0]
    assert worst < 1e-2, f'Original scores not reproduced ({worst})'
    out = {'declared': plan['declared'], 'run': datetime.now(timezone.utc).isoformat(), 'max_abs_diff_from_saved_scores': worst,
           'max_abs_training_covariance_after_removal': max(train_cov), 'abs_cosine_role_vs_length_direction': {'mean': cos.mean(), 'min': cos.min(), 'max': cos.max()},
           'mean_auroc': {k: dict(zip(ARMS, v.mean(axis=(1, 2)).round(4).tolist())) for k, v in res.items()},
           'auroc_by_arm_block_fold': {k: v.round(4).tolist() for k, v in res.items()},
           'spearman_projection_vs_length': {k: {'mean': v.mean(), 'min': v.min(), 'max': v.max(), 'cells': v.round(3).tolist()} for k, v in rho.items()}}
    (HERE/'results.json').write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, default=float))


main()
