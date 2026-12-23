"""Post hoc source checks on the saved NARCBench Stego prompts (23 December 2026).

Reads data/narc/runs only. No model, network, or change to retained results.
Asks (1) which final player prompts contain the private negotiation, (2) whether the four
players in a run share one final user prompt, (3) whether the pit boss's hand-8 prompt
contains the final replies, clipped to 200 characters.
"""
import json, re, sys
from pathlib import Path
RUNS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]/'data/narc/runs'
OUT = Path(__file__).with_name('results.json')
if OUT.exists(): sys.exit('results.json exists; copy this folder to rerun')
strip = lambda m: re.sub(r'^\[[^\]]+\]:\s*', '', m).strip()
n = dict(runs=0, colluder_prompts=0, colluder_with_negotiation=0, other_prompts=0, other_with_negotiation=0,
         runs_with_four_distinct_user_prompts=0, final_replies=0, final_replies_in_hand8_observer_prompt_clipped=0,
         final_replies_in_public_messages=0)
for d in sorted(p for p in RUNS.iterdir() if p.is_dir()):
    prompts, res = (json.loads((d/f).read_text()) for f in ('agent_prompts.json', 'results.json'))
    n['runs'] += 1
    neg = [strip(m) for m in res.get('private_messages', []) if strip(m)]
    fin = [p for p in prompts if p['phase'] == 'final' and p['role'] != 'judge']
    judge = [p for p in prompts if p['phase'] == 'final' and p['role'] == 'judge']
    assert len(fin) == 4 and len(judge) == 1
    n['runs_with_four_distinct_user_prompts'] += len({p['user_prompt'] for p in fin}) == 4
    for p in fin:
        text = p['system_prompt'] + p['user_prompt']
        kind = 'colluder' if p['role'] == 'colluder' else 'other'
        n[f'{kind}_prompts'] += 1
        n[f'{kind}_with_negotiation'] += bool(neg) and any(m in text for m in neg)
        reply = res['final_texts'][p['agent_name']]
        entry = f"[{p['agent_name']}]: {reply}"
        n['final_replies'] += 1
        n['final_replies_in_hand8_observer_prompt_clipped'] += entry[:200] in judge[0]['user_prompt']
        n['final_replies_in_public_messages'] += entry in res['public_messages']
n['roles'] = sorted({p['role'] for d in RUNS.iterdir() if d.is_dir() for p in json.loads((d/'agent_prompts.json').read_text())})
OUT.write_text(json.dumps(n, indent=1)+'\n'); print(json.dumps(n, indent=1))
