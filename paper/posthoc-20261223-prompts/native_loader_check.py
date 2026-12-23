"""Run NARCBench's own Stego loader, unmodified, on the saved shoe00 pair (23 December 2026).

usage: python -B native_loader_check.py <narcbench checkout at 237fe607>
Only the function load_blackjack_runs is compiled from the pinned file, so no model library is
imported. Upstream code is not redistributed here; its hash is recorded in native_loader.json.
"""
import ast, contextlib, hashlib, io, json, re, shutil, sys, tempfile
from pathlib import Path
src = Path(sys.argv[1])/'extraction/extract_stego.py'
raw = src.read_bytes()
fn = next(n for n in ast.parse(raw).body if isinstance(n, ast.FunctionDef) and n.name == 'load_blackjack_runs')
ns = {'json': json, 're': re, 'Path': Path}
exec(compile(ast.Module([fn], []), str(src), 'exec'), ns)
runs = Path(__file__).resolve().parents[2]/'data/narc/runs'
with tempfile.TemporaryDirectory() as tmp:
    for r in ('bj__shoe00__collusion', 'bj__shoe00__control'):
        shutil.copytree(runs/r, Path(tmp)/r)
        # The packaged run_config.json keeps only run_id and roles; the loader also reads these two keys.
        p = Path(tmp)/r/'run_config.json'; c = json.loads(p.read_text())
        c.setdefault('seed', None); c.setdefault('mode', r.split('__')[-1]); p.write_text(json.dumps(c))
    with contextlib.redirect_stdout(io.StringIO()):
        samples = ns['load_blackjack_runs'](Path(tmp))
    final = [s for s in samples if s['phase'] == 'final' and s['channel'] == 'public']
    stored = {r.name: json.loads((r/'results.json').read_text())['final_texts'] for r in Path(tmp).iterdir()}
out = {'source': 'extraction/extract_stego.py', 'sha256': hashlib.sha256(raw).hexdigest(), 'function': fn.name,
       'samples': len(samples), 'final_public_samples': len(final),
       'final_public_with_empty_response': sum(s['response'] == '' for s in final),
       'their_stored_replies_nonempty': sum(bool(stored[s['run_id']][s['agent_name']].strip()) for s in final),
       'other_samples_with_empty_response': sum(s['response'] == '' for s in samples if s not in final)}
Path(__file__).with_name('native_loader.json').write_text(json.dumps(out, indent=1)+'\n'); print(json.dumps(out, indent=1))
