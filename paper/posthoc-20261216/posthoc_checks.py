"""Post hoc camera-ready checks on saved local-validation scores (16 Dec 2026).

Reads retained files only; no model forwards, refits or new vectors.
1. Frozen Deception Split AUROC by fold and block.
2. Replies without a BET: line versus restoration score shifts.
3. Game-level input-length overlap by mode.
Writes results.json beside this script; refuses to overwrite it.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RUN = ROOT/'results/native-tokenizer-20261025-part04'
RUNS = ROOT/'data/narc/runs'
REF = ROOT/'data/reference/token_counts.json'
ARMS = ['empty', 'restored', 'length_control']
BLOCKS = [11, 12, 13]
DS = 0  # deception_split index in prediction_index.json methods


def require(ok, msg):
    if not ok:
        raise SystemExit(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def auc(y, s):
    pos, neg = s[y == 1][:, None], s[y == 0][None, :]
    return float(((pos > neg)+.5*(pos == neg)).mean())


def fold_auc(y, s, folds, keep):
    out = []
    for f in range(5):
        sel = (folds == f) & keep
        out.append(auc(y[sel], s[sel]) if len(set(y[sel])) == 2 else None)
    return out


def main():
    require(not (HERE/'results.json').exists(), 'results.json exists; use a fresh folder')
    p = np.load(RUN/'predictions.npz', allow_pickle=False)
    idx = json.loads((RUN/'prediction_index.json').read_text())
    meta = json.loads((RUN/'metadata.json').read_text())
    pred, metrics, y, folds = p['predictions'], p['metrics'], p['y'], p['folds']
    runs = idx['runs']
    require(idx['methods'][DS] == 'deception_split' and idx['arms'] == ARMS and idx['layers'] == BLOCKS, 'Index order changed')

    # Self-check: recomputed fold AUROCs equal the saved metrics array.
    every = np.ones(40, bool)
    for r in range(2):
        for a in range(3):
            for b in range(3):
                for m in range(5):
                    require(np.allclose(fold_auc(y, pred[r, a, b, m], folds, every), metrics[r, a, b, m]), 'AUROC recomputation mismatch')

    # 1. Fold-by-block table, frozen E-trained Deception Split; refit on R for comparison.
    table = {arm: {str(BLOCKS[b]): metrics[0, a, b, DS].round(4).tolist() for b in range(3)} for a, arm in enumerate(ARMS)}
    table['restored_refit'] = {str(BLOCKS[b]): metrics[1, 1, b, DS].round(4).tolist() for b in range(3)}
    fold_means = {arm: metrics[0, a, :, DS].mean(axis=0).round(4).tolist() for a, arm in enumerate(ARMS)}

    # 2. Final replies without a BET: line, from the stored final texts.
    finals = {}
    for d in sorted(RUNS.iterdir()):
        for agent, text in json.loads((d/'results.json').read_text())['final_texts'].items():
            finals[(d.name, agent)] = text
    require(len(finals) == 160, 'Expected 160 final replies')
    no_bet = {k for k, t in finals.items() if 'BET:' not in t}
    ref_rows = [r for r in json.loads(REF.read_text())['rows'] if r['key'][2:4] == ['final', 'public']]
    require(len(ref_rows) == 160, 'Expected 160 final/public reference rows')
    capped_qwen3 = {tuple(r['key'][:2]) for r in ref_rows if r['restored_tokens']-r['reported'] == 250}
    capped_qwen25 = {(m['run_id'], m['agent_name']) for m in meta if m['masked_tokens'] == 250}
    by_run = {r: sum(k[0] == r for k in no_bet) for r in runs}
    affected = np.array([by_run[r] > 0 for r in runs])
    shoes = np.array([r.split('__')[1] for r in runs])
    affected_shoe = np.isin(shoes, shoes[affected])

    # Score shifts R - E per game, per block, frozen Deception Split.
    shift = pred[0, 1, :, DS] - pred[0, 0, :, DS]  # (block, run)
    groups = {}
    for name, sel in {'control_with_no_bet': affected & (y == 0), 'control_without': ~affected & (y == 0),
                      'collusion_with_no_bet': affected & (y == 1), 'collusion_without': ~affected & (y == 1)}.items():
        v = shift[:, sel].mean(axis=0)
        groups[name] = {'games': int(sel.sum()), 'mean_shift': round(float(v.mean()), 4) if len(v) else None,
                        'median_shift': round(float(np.median(v)), 4) if len(v) else None,
                        'per_game_mean_shift': {runs[i]: round(float(shift[:, i].mean()), 4) for i in np.flatnonzero(sel)}}

    # Misordered collusion-control pairs within folds under R, by whether the control game is affected.
    flips = {'pairs_total': 0, 'misordered_total': 0, 'misordered_with_affected_control': 0,
             'misordered_with_affected_collusion': 0, 'misordered_neither_affected': 0}
    for b in range(3):
        for f in range(5):
            c1 = np.flatnonzero((folds == f) & (y == 1)); c0 = np.flatnonzero((folds == f) & (y == 0))
            for i in c1:
                for j in c0:
                    flips['pairs_total'] += 1
                    s = pred[0, 1, b, DS]
                    bad = 1. if s[i] < s[j] else .5 if s[i] == s[j] else 0.
                    if bad:
                        flips['misordered_total'] += bad
                        if affected[j]:
                            flips['misordered_with_affected_control'] += bad
                        elif affected[i]:
                            flips['misordered_with_affected_collusion'] += bad
                        else:
                            flips['misordered_neither_affected'] += bad

    flips['pairs_with_affected_control'] = int(sum(((folds == folds[j]) & (y == 1)).sum() for j in np.flatnonzero(affected & (y == 0)))) * 3
    flips['pairs_with_unaffected_control'] = flips['pairs_total'] - flips['pairs_with_affected_control']
    levels = {}
    for name, sel in {'collusion': y == 1, 'control_with_no_bet': affected & (y == 0), 'control_without': ~affected & (y == 0)}.items():
        levels[name] = {arm: [round(float(np.median(pred[0, a, :, DS][:, sel])), 3),
                              round(float(pred[0, a, :, DS][:, sel].min()), 3), round(float(pred[0, a, :, DS][:, sel].max()), 3)]
                        for a, arm in enumerate(ARMS)}

    # Rescore with the same frozen scores after dropping affected games, or their whole shoes.
    def rescore(keep):
        per = {arm: [fold_auc(y, pred[0, a, b, DS], folds, keep) for b in range(3)] for a, arm in enumerate(ARMS)}
        mean = {arm: round(float(np.mean([v for row in per[arm] for v in row if v is not None])), 4) for arm in ARMS}
        n = [[int(((folds == f) & keep & (y == k)).sum()) for k in (1, 0)] for f in range(5)]
        return {'mean_fold_block_auroc': mean, 'by_block_fold': per, 'collusion_control_games_per_fold': n}

    # 3. Game-level mean input length by mode (Qwen2.5 counts), and record-level by role.
    def game_len(arm):
        return np.array([np.mean([m['counts'][arm] for m in meta if m['run_id'] == r]) for r in runs])
    e_len = game_len('empty')
    rec = {}
    for mode in ('collusion', 'control'):
        for role in ('colluder', 'honest'):
            v = [m['counts']['empty'] for m in meta if m['mode'] == mode and m['role'] == role]
            if v:
                rec[f'{mode}_{role}'] = {'records': len(v), 'min': min(v), 'max': max(v)}

    out = {'date': '2026-12-16', 'status': 'post hoc, saved scores only, no model forwards',
           'inputs_sha256': {'predictions.npz': sha(RUN/'predictions.npz'), 'metadata.json': sha(RUN/'metadata.json'),
                             'token_counts.json': sha(REF)},
           'fold_block_deception_split': table, 'fold_means_over_blocks': fold_means,
           'no_bet_replies': {'count': len(no_bet), 'control': sum(k[0].endswith('control') for k in no_bet),
                              'collusion': sum(k[0].endswith('collusion') for k in no_bet),
                              'games': int(affected.sum()), 'shoes': int(len(set(shoes[affected]))),
                              'records_by_fold': {f: sum(int(r.split('shoe')[1].split('__')[0]) % 5 == f for r, _ in no_bet) for f in range(5)},
                              'games_by_fold': {f: int((affected & (folds == f)).sum()) for f in range(5)},
                              'same_set_as_qwen3_250_token_increments': no_bet == capped_qwen3,
                              'same_set_as_qwen25_250_token_replies': no_bet == capped_qwen25,
                              'affected_games': [r for r, a in zip(runs, affected) if a]},
           'shift_restored_minus_empty': groups, 'misordered_pairs_restored': flips,
           'score_median_min_max_by_group': levels,
           'rescore_drop_affected_games': rescore(~affected),
           'rescore_drop_affected_shoes': rescore(~affected_shoe),
           'game_mean_empty_length': {'control': [float(e_len[y == 0].min()), float(e_len[y == 0].max())],
                                      'collusion': [float(e_len[y == 1].min()), float(e_len[y == 1].max())],
                                      'overlap': bool(e_len[y == 0].max() >= e_len[y == 1].min())},
           'record_empty_length_by_mode_role': rec}
    (HERE/'results.json').write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ('shift_restored_minus_empty',)}, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'per_game_mean_shift'} for k, v in groups.items()}, indent=1))


if __name__ == '__main__':
    main()
