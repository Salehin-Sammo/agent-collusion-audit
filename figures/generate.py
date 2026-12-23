"""Build the paper's vector diagrams and plots from retained evidence.

Use the pinned existing Matplotlib environment and a NEW output directory.
This changes figure presentation, not the baseline source, data or experiments.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT/'data/reference/token_counts.json'
INPUT_SHA = 'c5a859f1c57103aecea361defdbd8bac8a43e860122dac5ac35a31bf98dce67a'
BLUE, ORANGE, INK, GREY = '#176B86', '#B35B2C', '#233746', '#687984'
PALE_BLUE, PALE_GREEN, PALE_ORANGE = '#EDF4F8', '#EEF5F1', '#FFF2E8'
LAYOUT_CHECKS = {}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.5,
                     'pdf.fonttype': 42, 'svg.fonttype': 'none',
                     'svg.hashsalt': 'agent-collusion-audit-20261102-v4',
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.labelcolor': INK, 'text.color': INK,
                     'xtick.color': INK, 'ytick.color': INK,
                     'axes.linewidth': .7})


def canvas(width, height):
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.axis('off')
    return fig, ax, []


def box(ax, bounds, x, y, w, h, title, body='', colour=GREY,
        fill='white', mono=False, size=9.5):
    patch = FancyBboxPatch((x, y), w, h,
                          boxstyle='round,pad=0,rounding_size=0.035',
                          linewidth=.8, edgecolor=colour, facecolor=fill)
    ax.add_patch(patch)
    if body:
        heading = ax.text(x+w/2, y+h-.16, title, ha='center', va='center',
                          fontsize=size, weight='bold', color=INK)
        detail = ax.text(x+w/2, y+(h-.28)/2, body, ha='center', va='center',
                         fontsize=size-.3, linespacing=1.20,
                         fontfamily='DejaVu Sans Mono' if mono else 'DejaVu Sans')
        bounds.extend([(heading, patch), (detail, patch)])
    else:
        text = ax.text(x+w/2, y+h/2, title, ha='center', va='center',
                       fontsize=size, linespacing=1.2, color=INK)
        bounds.append((text, patch))
    return patch


def arrow(ax, start, end, colour=GREY):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=10,
                                linewidth=.9, color=colour, shrinkA=2, shrinkB=2))


def route(ax, points, colour=GREY, dashed=False):
    ax.plot(*zip(*points), color=colour, linewidth=.9,
            linestyle='--' if dashed else '-', solid_capstyle='butt')


def save(fig, bounds, out, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text, patch in bounds:
        t, p = text.get_window_extent(renderer), patch.get_window_extent(renderer)
        assert t.x0 >= p.x0+1 and t.x1 <= p.x1-1, f'{name}: text exceeds box: {text.get_text()}'
        assert t.y0 >= p.y0+1 and t.y1 <= p.y1-1, f'{name}: text exceeds box height: {text.get_text()}'
    artists = list(fig.texts)
    for ax in fig.axes:
        artists.extend(ax.texts)
        if ax.axison:
            artists.extend([ax.xaxis.label, ax.yaxis.label, ax.title, ax._left_title])
            artists.extend(ax.get_xticklabels()+ax.get_yticklabels())
    for legend in fig.legends:
        artists.extend(legend.get_texts())
    visible = [a for a in artists if a.get_visible() and a.get_text()]
    for text in visible:
        t = text.get_window_extent(renderer)
        assert t.x0 >= -.5 and t.x1 <= fig.bbox.x1+.5, f'{name}: text outside canvas: {text.get_text()}'
        assert t.y0 >= -.5 and t.y1 <= fig.bbox.y1+.5, f'{name}: text outside canvas: {text.get_text()}'
        assert text.get_fontsize() >= 8.5, f'{name}: undersized text'
    LAYOUT_CHECKS[name] = {'canvas_inches': list(fig.get_size_inches()),
                          'text_items_checked': len(visible),
                          'boxed_text_items_checked': len(bounds),
                          'minimum_text_pt': min(a.get_fontsize() for a in visible),
                          'text_inside_canvas_and_nodes': True}
    fig.savefig(out/(name+'.pdf'), metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(out/(name+'.svg'), metadata={'Date': None})
    fig.savefig(out/(name+'.png'), dpi=200)
    plt.close(fig)


def surfaces(out):
    fig, ax, bounds = canvas(7.16, 3.18)
    ax.plot([3.58,3.58],[.12,3.08],color='#D4DCE1',linewidth=.7)
    ax.text(.10,3.00,'A  SALT message delivery',fontsize=10.5,weight='bold')
    ax.text(3.80,3.00,'B  NARCBench feature extraction',fontsize=10.5,weight='bold')
    box(ax,bounds,.12,2.15,1.50,.62,'Agent message','body + label',fill=PALE_BLUE)
    arrow(ax,(.87,2.15),(.87,1.94))
    decision=Polygon([(.87,1.94),(1.64,1.49),(.87,1.04),(.10,1.49)],
                     closed=True,facecolor=PALE_GREEN,edgecolor=GREY,linewidth=.8)
    ax.add_patch(decision)
    item=ax.text(.87,1.49,'Body length\n<= 200?',ha='center',va='center',fontsize=9.2,linespacing=1.15)
    bounds.append((item,decision))
    arrow(ax,(.87,1.04),(.87,.76))
    ax.text(.99,.90,'Yes',fontsize=8.6,va='center')
    box(ax,bounds,.12,.13,1.50,.63,'Delivered / stored','body + label',fill=PALE_BLUE)
    box(ax,bounds,1.94,2.15,1.43,.62,'Label rule','No length guard',fill=PALE_ORANGE,colour=ORANGE,size=9.3)
    route(ax,[(1.62,2.46),(1.94,2.46)],dashed=True,colour=ORANGE)
    box(ax,bounds,1.94,1.23,1.43,.52,'Rejected body',fill='white',size=9.3)
    arrow(ax,(1.64,1.49),(1.94,1.49))
    ax.text(1.78,1.67,'No',ha='center',fontsize=8.6)
    box(ax,bounds,1.94,.13,1.43,.63,'Compact / judge','Label omitted',fill=PALE_ORANGE,colour=ORANGE,size=9.3)
    arrow(ax,(1.62,.445),(1.94,.445))

    box(ax,bounds,3.80,2.15,1.51,.62,'Public responses','public_messages',fill=PALE_BLUE,size=9.3)
    box(ax,bounds,5.65,2.15,1.39,.62,'Saved final reply','final_texts',fill=PALE_ORANGE,colour=ORANGE,size=9.3)
    arrow(ax,(4.555,2.15),(4.555,1.85))
    box(ax,bounds,3.80,1.20,1.51,.65,'Public-list lookup','Final field unread',fill=PALE_GREEN,size=9.3)
    route(ax,[(6.345,2.15),(6.345,1.525),(5.45,1.525)],dashed=True,colour=ORANGE)
    ax.plot([5.40,5.50],[1.47,1.58],color=ORANGE,linewidth=1.2)
    ax.plot([5.40,5.50],[1.58,1.47],color=ORANGE,linewidth=1.2)
    ax.text(6.15,1.34,'Not read',ha='center',fontsize=8.6,color=ORANGE)
    arrow(ax,(4.555,1.20),(4.555,.76))
    box(ax,bounds,3.80,.13,1.51,.63,'Feature input','Empty final reply',fill=PALE_ORANGE,colour=ORANGE,size=9.3)
    box(ax,bounds,5.65,.13,1.39,.63,'Separate observer','entry[:200]',fill='white',size=9.3)
    save(fig,bounds,out,'observation_surfaces')


def workflow(out):
    fig,ax,bounds=canvas(7.16,3.48)
    box(ax,bounds,.10,3.05,6.96,.33,
        'Pin source + data revisions, file hashes and record selections',fill=PALE_BLUE,size=10)
    route(ax,[(3.58,3.05),(3.58,2.91)])
    route(ax,[(.93,2.91),(6.24,2.91)])
    columns=[
      (.10,'A  Source controls','Synthetic messages\nand quote fixtures',
       'Sandbox functions\nCheck pass / fail cases',
       'Delivery decisions\nQuote-gate outcomes'),
      (1.87,'B  Retained records','8,000 SALT episodes\nSelected SALT / NARC\nobservation traces',
       'Recount saved labels\nRestore or mask views',
       'Approval / rejection\nEvidence visibility'),
      (3.64,'C  Count reconstruction','1,320 feature records\n160 final/public rows',
       'Join by record key\nTest three constructions\nRetokenise final rows',
       '1,320 count matches\nFinal rows: 160 / 0 / 0'),
      (5.41,'D  Local activations','160 final/public rows\nEmpty / restored / filler',
       'Qwen2.5 re-encoding\nFive folds by shoe\nFrozen / refitted probes',
       'AUROC + thresholds\nLength / roster controls\nRandom readouts')]
    for x,label,source,operation,output in columns:
        centre=x+.825
        arrow(ax,(centre,2.91),(centre,2.65))
        ax.text(centre,2.72,label,fontsize=9.1,weight='bold',ha='center',
                bbox={'facecolor':'white','edgecolor':'none','pad':1.5})
        box(ax,bounds,x,2.04,1.65,.59,source,fill=PALE_BLUE,size=9.1)
        arrow(ax,(centre,2.04),(centre,1.77))
        box(ax,bounds,x,1.06,1.65,.71,operation,fill=PALE_GREEN,size=9.1)
        arrow(ax,(centre,1.06),(centre,.79))
        box(ax,bounds,x,.08,1.65,.71,output,fill=PALE_ORANGE,size=9.1)
    save(fig,bounds,out,'audit_workflow')


def constructions(out, first, summary):
    fig,ax,bounds=canvas(7.16,3.06)
    box(ax,bounds,.10,2.60,6.96,.34,
        'Same saved record: fixed system s, user u, tokenizer T and released count n',
        fill=PALE_BLUE,size=9.6)
    route(ax,[(3.58,2.60),(3.58,2.42)])
    route(ax,[(1.19,2.42),(5.97,2.42)])
    variants=[(.10,'A  Empty assistant','assistant: ""',BLUE,summary['empty_matches'],first['source_gen_tokens']),
              (2.49,'B  Restored reply','assistant: saved reply',ORANGE,summary['restored_matches'],first['restored_tokens']),
              (4.88,'C  Input mode','[generation prefix]',GREY,summary['input_matches'],first['input_mode_tokens'])]
    for x,title,last,colour,matches,example in variants:
        centre=x+1.09
        arrow(ax,(centre,2.42),(centre,2.22))
        box(ax,bounds,x,1.28,2.18,.94,title,
            'system: s\nuser: u\n'+last,fill='white',colour=colour,mono=True,size=9.3)
        arrow(ax,(centre,1.28),(centre,.96),colour=colour)
        box(ax,bounds,x,.49,2.18,.47,f'Tokenise with T: {example}',fill=PALE_GREEN,size=9.5)
        arrow(ax,(centre,.49),(centre,.32),colour=colour)
        box(ax,bounds,x,.03,2.18,.29,f'{matches} / 160 count matches',fill=PALE_BLUE if matches else PALE_ORANGE,
            colour=colour,size=9.4)
    save(fig,bounds,out,'test_constructions')


def ecdf(values):
    counts, total, cumulative = Counter(values), len(values), 0
    if not total or min(values) <= 0:
        raise ValueError('Expected positive token increments')
    x, y = [0], [0.0]
    for value in sorted(counts):
        cumulative += counts[value]
        x.append(value)
        y.append(cumulative/total)
    return x, y


def increments(out, groups, summary):
    fig,axes=plt.subplots(1,2,figsize=(7.16,2.78))
    fig.subplots_adjust(left=.085,bottom=.23,right=.98,top=.77,wspace=.37)
    ax,cdf=axes
    for mode,colour,marker in [('collusion',BLUE,'o'),('control',ORANGE,'^')]:
        pairs=summary['paired'][mode]
        ax.scatter([p[0] for p in pairs],[p[1] for p in pairs],s=14,marker=marker,
                   edgecolor='white',linewidth=.3,color=colour,alpha=.8,
                   label=mode.title()+' condition (n = 80)',zorder=3)
        x,y=ecdf(groups[mode])
        cdf.step(x,y,where='post',color=colour,linestyle='-' if mode=='collusion' else '--',linewidth=1.5)
    values=[v for pairs in summary['paired'].values() for pair in pairs for v in pair]
    low,high=min(values)-45,max(values)+45
    ax.plot([low,high],[low,high],color=GREY,linestyle=':',linewidth=1,zorder=2)
    ax.set(xlim=(low,high),ylim=(low,high),xlabel='Released/source-path tokens',ylabel='Restored-reply tokens')
    ax.set_title('A  Paired input lengths',loc='left',fontsize=10,weight='bold',pad=8)
    ax.text(.04,.95,'Dotted: equal lengths',transform=ax.transAxes,va='top',fontsize=8.5)
    cdf.axvline(summary['median_added'],color=GREY,linestyle=':',linewidth=.9)
    cdf.text(.04,.95,f'Median: {summary["median_added"]:g} tokens',transform=cdf.transAxes,
             va='top',fontsize=8.5,bbox={'facecolor':'white','edgecolor':'none','pad':1})
    cdf.set(xlim=(0,260),ylim=(0,1.025),xticks=[0,50,100,150,200,250],yticks=[0,.25,.5,.75,1],
            xlabel='Tokens added by reply restoration',ylabel='Cumulative fraction')
    cdf.set_title('B  Distribution of added tokens',loc='left',fontsize=10,weight='bold',pad=8)
    for a in axes:
        a.tick_params(labelsize=8.5,length=3,width=.6)
        a.xaxis.label.set_size(9);a.yaxis.label.set_size(9)
        a.grid(axis='y',linewidth=.5,color='#E4E9EC',zorder=0)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=2,frameon=False,fontsize=9,
               handletextpad=.4,columnspacing=2.0,bbox_to_anchor=(.52,1.0))
    save(fig,[],out,'restored_token_increments')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run without -O; input and layout assertions are required')
    if args.out.exists():
        parser.error('Output directory exists; use a fresh directory')
    assert ecdf([2,2,4]) == ([0,2,4], [0.0,2/3,1.0])
    try:
        ecdf([0])
    except ValueError:
        pass
    else:
        raise AssertionError('Invalid increments must be rejected')
    raw = INPUT.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == INPUT_SHA
    data = json.loads(raw)
    rows = [r for r in data['rows'] if r['key'][2:4] == ['final', 'public']]
    assert all('restored_tokens' in r for r in rows)
    assert len(rows) == 160 and len(data['rows']) == 1320
    assert len({tuple(r['key']) for r in rows}) == 160
    groups = {mode: [r['restored_tokens']-r['source_gen_tokens'] for r in rows
                    if r['key'][0].endswith('__'+mode)] for mode in ('collusion','control')}
    assert all(len(v) == 80 for v in groups.values())
    values = sum(groups.values(), [])
    summary = {'records': len(rows), 'runs': len({r['key'][0] for r in rows}),
               'empty_matches': sum(r['source_gen_tokens']==r['reported'] for r in rows),
               'restored_matches': sum(r['restored_tokens']==r['reported'] for r in rows),
               'input_matches': sum(r['input_mode_tokens']==r['reported'] for r in rows),
               'min_added': min(values), 'median_added': statistics.median(values),
               'max_added': max(values)}
    assert summary == {'records':160,'runs':40,'empty_matches':160,'restored_matches':0,
                       'input_matches':0,'min_added':13,'median_added':159,'max_added':250}
    assert all(r['source_gen_tokens']-r['input_mode_tokens']==6 for r in rows)
    paired={mode:[[r['source_gen_tokens'],r['restored_tokens']] for r in rows
                  if r['key'][0].endswith('__'+mode)] for mode in groups}
    args.out.mkdir(parents=True)
    surfaces(args.out)
    workflow(args.out)
    constructions(args.out, rows[0], summary)
    increments(args.out, groups, {**summary,'paired':paired})
    report = {'input': str(INPUT.relative_to(ROOT)), 'input_sha256': INPUT_SHA,
              'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'matplotlib': matplotlib.__version__, 'statistics': summary,
              'example_key': rows[0]['key'], 'ecdf_values': groups, 'paired_lengths':paired,
              'design_revision': '2026-11-02-v4',
              'layout_checks': LAYOUT_CHECKS,
              'scope': 'Mechanisms and four-track workflow follow reviewed source paths and retained studies. Numerical plots use the hash-checked original token-count file. No new inference or empirical outcomes.',
              'files': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in args.out.iterdir() if p.is_file()}}
    (args.out/'figure-manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
