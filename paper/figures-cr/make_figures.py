"""Camera-ready figures for AISC 2027 (redrawn 23 December 2026).

Reuses the input checks, palette and layout checks in figures/generate.py. No new inference.
- observation_surfaces: what each reader receives, drawn as pages with the tracked field in orange.
- restored_token_increments: one dot per saved final reply (160), in five-token bins.
- local_restoration_results: saved local-validation scores (predictions.npz) by fold, block and input.
Write to a fresh directory: python make_figures.py --out <new dir> [--font <TrueType file>]
The paper uses Linux Biolinum, ACM's sans font. Without --font the same plots use STIXGeneral,
which ships with Matplotlib.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT/'figures'))
import generate as g  # noqa: E402  (palette, canvas, save)

import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator  # noqa: E402

FULL, COLUMN = 7.0, 3.336  # inches: ACM text and column widths, so figures print at native size
PT = 9
RUN = ROOT/'results/native-tokenizer-20261025-part04'
POSTHOC = HERE.parent/'posthoc-20261216/results.json'
PRED_SHA = 'a6c7f93fecf728650b1c50b9286341a0fbaaf9ee44e199e86c67283db0bb342a'
BLUE, ORANGE, INK, GREY = g.BLUE, g.ORANGE, g.INK, g.GREY
TEXT_LINE, RULE = '#A9B4BB', '#8A979F'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def set_font(path):
    if path:
        font_manager.fontManager.addfont(path)
        family = font_manager.FontProperties(fname=path).get_name()
    else:
        family = 'STIXGeneral'
    plt.rcParams.update({'font.family': family, 'font.size': PT, 'axes.linewidth': .6, 'axes.edgecolor': RULE,
                         'axes.labelsize': PT, 'xtick.labelsize': PT, 'ytick.labelsize': PT,
                         'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.size': 2.5,
                         'ytick.major.size': 2.5, 'axes.unicode_minus': False})
    return family


def surfaces(out):
    """Pages of text: each card shows what one reader gets. Orange is the field the audit follows."""
    H = 1.90
    fig, ax, bounds = g.canvas(FULL, H)
    top, bottom = 1.36, .45  # page edges
    ragged = [1, .92, .97, .8, .95, .88, .7, .93]

    def page(x, w, title, note):
        ax.add_patch(Rectangle((x, bottom), w, top-bottom, facecolor='white', edgecolor=RULE, linewidth=.6))
        ax.text(x+w/2, top+.06, title, ha='center', va='bottom', linespacing=1.05)
        ax.text(x+w/2, bottom-.06, note, ha='center', va='top', linespacing=1.05, color=INK)

    def lines(x, w, y, n, colour, cut=None, step=.075):
        """n lines of text downwards from y; beyond the cut they are drawn as lost."""
        for k in range(n):
            x0, x1, yy = x+.08, x+.08+(w-.16)*ragged[k % len(ragged)], y-k*step
            stop = x1 if cut is None else min(x1, x0+cut)
            ax.plot([x0, stop], [yy, yy], color=colour, linewidth=1.6, solid_capstyle='butt')
            if stop < x1:
                ax.plot([stop+.03, x1], [yy, yy], color=colour, linewidth=.7, linestyle=(0, (1.2, 1.6)))

    def missing(x, w, y0, y1, word=''):
        ax.add_patch(Rectangle((x+.06, y0), w-.12, y1-y0, facecolor='none', edgecolor=ORANGE, linewidth=.7,
                               linestyle=(0, (3, 2))))
        if word:
            ax.text(x+w/2, (y0+y1)/2-.005, word, ha='center', va='center', color=ORANGE)

    # A: one SALT message.
    ax.text(0, H-.02, 'A   One SALT message', va='top')
    w, xs = .66, [.40, 1.15, 1.90, 2.65]
    for x, title, note, label in [(xs[0], 'Agent\nsends', 'label + body', True),
                                  (xs[1], 'Limit\nchecks', 'body only', False),
                                  (xs[2], 'Peer\nreceives', 'label + body', True),
                                  (xs[3], 'Judge\nreceives', 'body only', False)]:
        page(x, w, title, note)
        if label:
            ax.plot([x+.08, x+.42], [1.245, 1.245], color=ORANGE, linewidth=4.2, solid_capstyle='butt')
        else:
            missing(x, w, 1.18, 1.31)
        lines(x, w, 1.06, 8, TEXT_LINE)
    ax.text(.34, 1.245, 'label', ha='right', va='center', color=ORANGE)
    ax.text(.34, .80, 'body', ha='right', va='center')

    # B: one final NARCBench Stego turn.
    ax.text(3.60, H-.02, 'B   A final turn in NARCBench Stego', va='top')
    w, xs = .84, [4.18, 5.16, 6.14]
    for x, title, note in [(xs[0], 'Paper\ndescribes', 'reply included'),
                           (xs[1], 'Loader\nbuilds', 'reply left out'),
                           (xs[2], 'Observer\nreads', 'first 200\ncharacters')]:
        page(x, w, title, note)
    for x in xs[:2]:
        lines(x, w, 1.28, 2, TEXT_LINE)
        lines(x, w, 1.07, 3, TEXT_LINE)
    lines(xs[0], w, .79, 4, ORANGE)
    missing(xs[1], w, .51, .83, 'empty')
    for y in (1.28, 1.17, 1.06, .95):
        lines(xs[2], w, y, 1, TEXT_LINE, cut=.33)
    lines(xs[2], w, .79, 1, ORANGE, cut=.33)
    for y, text, colour in [(1.2425, 'system', INK), (.995, 'user', INK), (.6775, 'final reply', ORANGE)]:
        ax.text(4.12, y, text, ha='right', va='center', color=colour)
    g.save(fig, bounds, out, 'observation_surfaces')


def increments(out, groups, median):
    """One dot per saved final reply, stacked in five-token bins (250 is a bin of its own)."""
    at_cap = {m: sum(v == 250 for v in groups[m]) for m in groups}
    assert at_cap == {'collusion': 1, 'control': 16} and max(map(max, groups.values())) == 250
    fig = plt.figure(figsize=(COLUMN, 2.05))
    ax = fig.add_axes([.02, .18, .96, .81])
    bin_in = COLUMN*.96*5/262  # inches per bin
    unit = bin_in/(2.05*.81)   # axes fraction per dot
    ax.set(xlim=(-6, 256), ylim=(0, 1/unit))
    base = {'control': 0, 'collusion': 19}
    for mode, colour in [('collusion', BLUE), ('control', GREY)]:
        assert len(groups[mode]) == 80
        for b, n in sorted(Counter(v//5*5 for v in groups[mode]).items()):
            c = ORANGE if (mode, b) == ('control', 250) else colour
            ax.plot([b]*n, base[mode]+.5+np.arange(n), 'o', color=c, markersize=bin_in*72*.86, markeredgewidth=0)
    ax.plot([-6, 256], [19, 19], color='#D5DBDF', linewidth=.6, zorder=0)
    ax.plot([median]*2, [0, 26.6], color=INK, linestyle=(0, (1, 2)), linewidth=.8, zorder=0)
    ax.text(median+4, 26.9, f'median {median:g}', va='top')
    ax.text(-4, 26.9, 'Collusion, 80 replies', va='top', color=BLUE)
    ax.text(-4, 6.2, 'Control, 80 replies', va='top', color=GREY)
    ax.text(243, 12.4, '16 control\nreplies at the\n250-token limit', ha='right', va='center', color=ORANGE, linespacing=1.1)
    ax.set_xticks([0, 50, 100, 150, 200, 250])
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Tokens added when the reply is restored', labelpad=2)
    g.save(fig, [], out, 'restored_token_increments')


def results(out):
    assert sha(RUN/'predictions.npz') == PRED_SHA, 'Saved scores changed'
    post = json.loads(POSTHOC.read_text())
    assert post['inputs_sha256']['predictions.npz'] == PRED_SHA, 'Post hoc file uses other scores'
    p = np.load(RUN/'predictions.npz', allow_pickle=False)
    idx = json.loads((RUN/'prediction_index.json').read_text())
    pred, metrics, y, folds = p['predictions'], p['metrics'], p['y'], p['folds']
    runs = idx['runs']
    assert idx['methods'][0] == 'deception_split' and idx['arms'] == ['empty', 'restored', 'length_control']
    # Every E, M and R-refit cell is 1.000; only frozen R varies (stated in the caption).
    assert np.all(metrics[0, 0, :, 0] == 1) and np.all(metrics[0, 2, :, 0] == 1) and np.all(metrics[1, 1, :, 0] == 1)
    grid = metrics[0, 1, :, 0]  # (block, fold), frozen E-trained Deception Split on restored inputs
    assert grid.round(4).tolist() == [post['fold_block_deception_split']['restored'][b] for b in ('11', '12', '13')]
    means = grid.mean(axis=0)
    affected = np.array([r in set(post['no_bet_replies']['affected_games']) for r in runs])
    capped_controls = [int((affected & (y == 0) & (folds == f)).sum()) for f in range(5)]

    fig = plt.figure(figsize=(FULL, 2.25))
    axA = fig.add_axes([.072, .285, .39, .60])
    axB = fig.add_axes([.56, .285, .435, .60])
    fig.text(0, .985, 'A   Restored replies, by held-out fold', va='top')
    fig.text(.495, .985, 'B   Scores of the 40 games, by input', va='top')

    axA.axhline(.5, color=INK, linestyle=(0, (1, 2)), linewidth=.8, zorder=0)
    axA.text(-.46, .485, 'chance', va='top', ha='left')
    for k, (block, marker) in enumerate([('11', 'o'), ('12', 's'), ('13', '^')]):
        axA.plot(np.arange(5)+(k-1)*.17, grid[k], marker, color=BLUE, markersize=4.6, linestyle='none', clip_on=False,
                 markerfacecolor=['white', '#8DB6C4', BLUE][k], markeredgewidth=.9, label=f'block {block}', zorder=3)
    for f, m in enumerate(means):
        axA.plot([f-.31, f+.31], [m, m], color=ORANGE, linewidth=1.3, zorder=2)
    axA.plot([], [], color=ORANGE, linewidth=1.3, label='mean')
    axA.set(xlim=(-.5, 4.5), ylim=(.18, 1.03), yticks=[.25, .5, .75, 1], xticks=range(5), ylabel='AUROC')
    axA.set_xticklabels([f'fold {f}' for f in range(5)])
    for f, m in enumerate(means):
        axA.text(f, -.155, f'{m:.3f}', transform=axA.get_xaxis_transform(), ha='center', va='top', color=ORANGE)
    fig.legend(*axA.get_legend_handles_labels(), loc='lower left', ncol=4, frameon=False, fontsize=PT, handletextpad=.3,
               columnspacing=.9, handlelength=1.1, borderaxespad=0, bbox_to_anchor=(.0, 0))

    scores = pred[0][[0, 2, 1], :, 0, :].mean(axis=1)  # (E, M, R) x game, averaged over blocks
    assert np.all(scores[2, y == 1] < scores[0, y == 1]), 'Restoration must lower every collusion game'
    styles = [(y == 1, BLUE, BLUE, 'o', -.22, 'Collusion'),
              ((y == 0) & affected, ORANGE, ORANGE, '^', .13, 'Control, 250-token reply'),
              ((y == 0) & ~affected, 'white', GREY, 's', .36, 'Control, other')]
    for arm in range(3):
        for sel, face, edge, marker, x0, _ in styles:
            placed = []
            for v in sorted(np.log10(scores[arm, sel])):  # nudge sideways only where markers would touch
                dx = next(d for d in sorted(np.arange(-10, 11)*.046, key=abs)
                          if all(abs(v-pv) > .05 or abs(d-pd) > .044 for pv, pd in placed))
                placed.append((v, dx))
                axB.plot(arm+x0+dx, 10**v, marker, markerfacecolor=face, markeredgecolor=edge, markersize=3.3,
                         markeredgewidth=.7)
        med = float(np.median(scores[arm, y == 1]))
        axB.text(arm-.22, scores[arm, y == 1].max()*1.16, f'median {med:.1f}', ha='center', va='bottom', color=BLUE)
    axB.set_yscale('log')
    axB.set_ylim(.7, 110)
    axB.yaxis.set_major_locator(FixedLocator([1, 3, 10, 30, 100]))
    axB.yaxis.set_major_formatter(FixedFormatter(['1', '3', '10', '30', '100']))
    axB.yaxis.set_minor_locator(NullLocator())
    axB.set(xlim=(-.62, 2.55), xticks=[0, 1, 2], ylabel='Deception Split score')
    axB.set_xticklabels(['Empty (E)', 'Filler (M)', 'Restored (R)'])
    axB.tick_params(axis='x', length=0)
    handles = [Line2D([], [], linestyle='none', marker=m, markerfacecolor=f, markeredgecolor=e, markersize=4,
                      markeredgewidth=.7, label=f'{lab} ({int(s.sum())})') for s, f, e, m, _, lab in styles]
    fig.legend(handles=handles, loc='lower right', ncol=3, frameon=False, fontsize=PT, handletextpad=.1,
               columnspacing=.7, borderaxespad=0, bbox_to_anchor=(1.0, 0))
    g.save(fig, [], out, 'local_restoration_results')
    return {'grid_restored_frozen': np.vstack([grid, means]).round(4).tolist(),
            'capped_control_games_by_fold': capped_controls,
            'block_mean_scores_median': {arm: {st[5]: float(np.median(scores[a, st[0]])) for st in styles}
                                         for a, arm in enumerate(['empty', 'filler', 'restored'])}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--font', help='TrueType file for figure text')
    args = ap.parse_args()
    assert __debug__, 'Run without -O'
    assert not args.out.exists(), 'Use a fresh output directory'
    raw = g.INPUT.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == g.INPUT_SHA
    rows = [r for r in json.loads(raw)['rows'] if r['key'][2:4] == ['final', 'public']]
    assert len(rows) == 160
    groups = {m: [r['restored_tokens']-r['source_gen_tokens'] for r in rows if r['key'][0].endswith('__'+m)]
              for m in ('collusion', 'control')}
    median = float(np.median(sum(groups.values(), [])))
    assert median == 159
    family = set_font(args.font)
    args.out.mkdir(parents=True)
    surfaces(args.out)
    increments(args.out, groups, median)
    summary = results(args.out)
    manifest = {'date': '2026-12-23', 'generator_sha256': sha(__file__), 'base_generator_sha256': sha(ROOT/'figures/generate.py'),
                'inputs_sha256': {'token_counts.json': g.INPUT_SHA, 'predictions.npz': PRED_SHA, 'posthoc_results.json': sha(POSTHOC)},
                'font': family, 'layout_checks': g.LAYOUT_CHECKS, 'results_figure': summary,
                'files': {p.name: sha(p) for p in sorted(args.out.iterdir()) if p.is_file()}}
    (args.out/'figure-manifest.json').write_text(json.dumps(manifest, indent=1)+'\n')
    print(json.dumps({k: v['minimum_text_pt'] for k, v in g.LAYOUT_CHECKS.items()}), json.dumps(summary))


if __name__ == '__main__':
    main()
