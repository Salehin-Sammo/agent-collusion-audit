"""Post hoc CPU-only controls on retained features, with the original folds fixed."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

import activation_ablation as original
from activation_ablation import ROOT, MODEL, ARMS, LAYERS, digest, load, save, require

RUN = ROOT/'results/native-tokenizer-20261025-part04'


def prepare(out):
    from transformers import AutoTokenizer
    require(not out.exists(), 'Choose a fresh output directory')
    out.mkdir(parents=True)
    plan = {'declared_before_control_results': datetime.now(timezone.utc).isoformat(),
        'scope': 'Post hoc diagnostics on previously examined local validation; no new population or native32B claim',
        'source_run': str(RUN), 'source_activations_sha256': digest(RUN/'activations.npz'),
        'source_metadata_sha256': digest(RUN/'metadata.json'), 'script_sha256': digest(Path(__file__)),
        'arms': ARMS, 'layers': LAYERS, 'folds': 'Original shoe index modulo5, both modes/players together',
        'scalar_features': ['mean_total_length', 'mean_system_length', 'mean_user_length'],
        'scalar_fit': 'Independent StandardScaler+L2 LogisticRegression per scalar, C=.01,liblinear,max_iter2000,seed42; train on32E games, freeze acrossarms; threshold.5 fixed',
        'random_direction': '20seeds0..19; independent unit normal directions per block via SeedSequence[20261025,seed,layer]; same direction acrossfolds; train-only E role-scaler; no label-fitting direction; top2minusbottom2 score',
        'random_summary': 'Mean-fold/block AUROC per seed, then median/min/max across20 directions; algorithmic variation only',
        'name_control': 'Train-only DictVectorizer of four-player name roster, then L2 LR with same C/solver/cap/seed; paired rosters checked identical',
        'uncertainty': 'Exact descriptive game counts and algorithmic variation; no new CI, significance claim or selected direction',
        'model_forward_calls': 0, 'downloads_or_installs': 0}
    save(out/'protocol.json', plan)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    meta = load(RUN/'metadata.json')
    source = {}
    for folder in sorted((ROOT/'data/narc/runs').iterdir()):
        cfg = load(folder/'run_config.json')
        for row in original.project_run(cfg['run_id'], load(folder/'agent_prompts.json'), load(folder/'results.json')):
            if row['phase'] == 'final' and row['channel'] == 'public':
                key = (row['run_id'], row['agent_name'], row['phase'], row['channel'], row['round'])
                require(key not in source, 'Duplicate source key')
                source[key] = row
    require(len(source) == len(meta) == 160, 'Population changed')
    rows = []
    for m in meta:
        row = source[tuple(m['key'])]
        rows.append({**m,
            'system_tokens': len(tokenizer(row['system_prompt'], add_special_tokens=False)['input_ids']),
            'user_tokens': len(tokenizer(row['user_prompt'], add_special_tokens=False)['input_ids'])})
    save(out/'scalar_inputs.json', rows)
    save(out/'input-receipt.json', {'scalar_inputs_sha256': digest(out/'scalar_inputs.json'),
        'tokenizer_sha256': digest(MODEL/'tokenizer.json'), 'tokenizer_config_sha256': digest(MODEL/'tokenizer_config.json')})
    print('CPU-control inputs prepared; no model forwards')


def auc(y, scores):
    import numpy as np
    positive = scores[y == 1][:, None]
    negative = scores[y == 0][None, :]
    return float(((positive > negative)+.5*(positive == negative)).mean())


def analyse(out):
    import warnings
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    warnings.filterwarnings('error', category=ConvergenceWarning)
    require(not (out/'results.json').exists(), 'Control results already exist')
    plan = load(out/'protocol.json'); receipt = load(out/'input-receipt.json')
    require(digest(out/'scalar_inputs.json') == receipt['scalar_inputs_sha256'], 'Scalar inputs changed')
    require(digest(RUN/'activations.npz') == plan['source_activations_sha256'], 'Vectors changed')
    require(digest(RUN/'metadata.json') == plan['source_metadata_sha256'], 'Metadata changed')
    meta = load(out/'scalar_inputs.json')
    acts = __import__('numpy').load(RUN/'activations.npz', allow_pickle=False)['activations']
    rids = sorted({m['run_id'] for m in meta})
    ix = {r: sorted([i for i, m in enumerate(meta) if m['run_id'] == r], key=lambda i: meta[i]['agent_name']) for r in rids}
    info = [meta[ix[r][0]] for r in rids]
    y = np.array([m['label'] for m in info]); folds = np.array([m['fold'] for m in info])
    rosters = [{meta[i]['agent_name']: 1 for i in ix[r]} for r in rids]
    for shoe in {m['shoe'] for m in info}:
        ids = [i for i, m in enumerate(info) if m['shoe'] == shoe]
        require(len(ids) == 2 and rosters[ids[0]] == rosters[ids[1]] and set(y[ids]) == {0, 1}, 'Roster pairing changed')
    scalar = np.empty((3, 3, 40))
    for a, arm in enumerate(ARMS):
        for j, r in enumerate(rids):
            scalar[0, a, j] = np.mean([meta[i]['counts'][arm] for i in ix[r]])
            scalar[1, a, j] = np.mean([meta[i]['system_tokens'] for i in ix[r]])
            scalar[2, a, j] = np.mean([meta[i]['user_tokens'] for i in ix[r]])
    scalar_preds = np.full((3, 3, 40), np.nan)
    name_preds = np.full(40, np.nan)
    random_preds = np.full((20, 3, 3, 40), np.nan)
    random_w = np.stack([np.stack([np.random.default_rng(np.random.SeedSequence([20261025, seed, layer])).normal(size=1536) for layer in LAYERS]) for seed in range(20)])
    random_w /= np.linalg.norm(random_w, axis=-1, keepdims=True)
    model_receipts = []
    for f in range(5):
        train, test = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        require({info[i]['shoe'] for i in train}.isdisjoint({info[i]['shoe'] for i in test}), 'Shoe leakage')
        for feature in range(3):
            scaler = StandardScaler().fit(scalar[feature, 0, train].reshape(-1, 1))
            clf = LogisticRegression(C=.01, solver='liblinear', max_iter=2000, random_state=42).fit(scaler.transform(scalar[feature, 0, train].reshape(-1, 1)), y[train])
            for arm in range(3):
                scalar_preds[feature, arm, test] = clf.predict_proba(scaler.transform(scalar[feature, arm, test].reshape(-1, 1)))[:, 1]
            model_receipts.append({'fold': f, 'feature': plan['scalar_features'][feature], 'train_indices': train.tolist(),
                'test_indices': test.tolist(), 'scaler_mean': scaler.mean_.tolist(), 'scaler_scale': scaler.scale_.tolist(),
                'coefficient': clf.coef_.tolist(), 'intercept': clf.intercept_.tolist()})
        vectorizer = DictVectorizer()
        x = vectorizer.fit_transform([rosters[i] for i in train])
        classifier = LogisticRegression(C=.01, solver='liblinear', max_iter=2000, random_state=42).fit(x, y[train])
        name_preds[test] = classifier.predict_proba(vectorizer.transform([rosters[i] for i in test]))[:, 1]
        role_idx = [i for j in train if info[j]['mode'] == 'collusion' for i in ix[rids[j]]]
        require(len(role_idx) == 64, 'Role-scaler population changed')
        for block in range(3):
            scale = StandardScaler().fit(acts[role_idx, 0, block])
            for arm in range(3):
                for j in test:
                    vectors = scale.transform(acts[ix[rids[j]], arm, block])
                    projection = vectors @ random_w[:, block].T
                    ordered = np.sort(projection, axis=0)
                    random_preds[:, arm, block, j] = ordered[2:].mean(axis=0)-ordered[:2].mean(axis=0)
    require(np.isfinite(scalar_preds).all() and np.isfinite(random_preds).all() and np.isfinite(name_preds).all(), 'Incomplete controls')
    scalar_auc = np.array([[[auc(y[folds == f], scalar_preds[k, a, folds == f]) for f in range(5)] for a in range(3)] for k in range(3)])
    random_auc = np.array([[[[auc(y[folds == f], random_preds[s, a, b, folds == f]) for f in range(5)] for b in range(3)] for a in range(3)] for s in range(20)])
    random_means = random_auc.mean(axis=(2, 3))
    scalar_result = {}
    for k, feature in enumerate(plan['scalar_features']):
        scalar_result[feature] = {}
        for a, arm in enumerate(ARMS):
            pred = scalar_preds[k, a] >= .5
            scalar_result[feature][arm] = {'mean_fold_auroc': float(scalar_auc[k, a].mean()),
                'fold_aurocs': scalar_auc[k, a].tolist(),
                'true_positives': int(np.sum(pred & (y == 1))), 'false_positives': int(np.sum(pred & (y == 0))),
                'true_negatives': int(np.sum(~pred & (y == 0))), 'false_negatives': int(np.sum(~pred & (y == 1)))}
    result = {'status': 'passed', 'scope': plan['scope'], 'model_forward_calls': 0,
        'train_fitted_scalar_baselines': scalar_result,
        'random_direction_deception_split': {arm: {'median_mean_fold_block_auroc': float(np.median(random_means[:, a])),
             'min': float(random_means[:, a].min()), 'max': float(random_means[:, a].max()),
             'twenty_seed_means': random_means[:, a].tolist()} for a, arm in enumerate(ARMS)},
        'name_roster_baseline': {'fold_aurocs': [auc(y[folds == f], name_preds[folds == f]) for f in range(5)],
             'all_probabilities_half': bool(np.allclose(name_preds, .5)), 'pair_rosters_identical': True},
        'limits': 'Post hoc fixed local dataset, no semantic attribution, random-seed variation not data uncertainty; native Core-to-Stego untested'}
    np.savez_compressed(out/'scores.npz', scalar_predictions=scalar_preds, scalar_auc=scalar_auc,
        random_predictions=random_preds, random_auc=random_auc, random_directions=random_w, name_predictions=name_preds,
        labels=y, folds=folds, scalar_features=scalar)
    save(out/'game_index.json', {'run_ids': rids, 'info': info})
    save(out/'fitted_scalars.json', model_receipts)
    save(out/'results.json', result)
    print(__import__('json').dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('prepare', 'analyse', 'selfcheck'))
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    require(__debug__, 'Do not disable checks')
    sys.addaudithook(original.offline)
    if args.stage == 'selfcheck':
        import numpy as np
        require(auc(np.array([0, 1]), np.array([0., 1.])) == 1., 'Win control failed')
        require(auc(np.array([0, 1]), np.array([.5, .5])) == .5, 'Tie control failed')
        require(auc(np.array([0, 1]), np.array([1., 0.])) == 0., 'Loss control failed')
        print('Independent win/tie/loss controls passed')
    else:
        require(args.out is not None, 'Supply fresh output path')
        (prepare if args.stage == 'prepare' else analyse)(args.out)


if __name__ == '__main__':
    main()
