"""Post hoc encoding validation of the fixed local study; original runs are unchanged."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import activation_ablation as original
from activation_ablation import ROOT, MODEL, LAYERS, ARMS, load, save, digest, require, ids_hash


def prepare():
    from transformers import AutoTokenizer
    _, old_meta, _ = original.prepare()
    rows = []
    for folder in sorted((ROOT/'data/narc/runs').iterdir()):
        cfg = load(folder/'run_config.json')
        rows.extend(original.project_run(cfg['run_id'], load(folder/'agent_prompts.json'), load(folder/'results.json')))
    rows = [r for r in rows if r['phase'] == 'final' and r['channel'] == 'public']
    t = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False)
    neutral = t('x', add_special_tokens=False)['input_ids']
    require(len(neutral) == 1 and neutral[0] not in t.all_special_ids, 'Invalid filler token')
    inputs, meta = [], []
    for row, old in zip(rows, old_meta, strict=True):
        messages = [{'role': 'system', 'content': row['system_prompt']},
                    {'role': 'user', 'content': row['user_prompt']}]
        variants = [t(t.apply_chat_template(messages+[{'role': 'assistant', 'content': reply}], tokenize=False))['input_ids']
                    for reply in ('', row['stored_final'])]
        a, b = variants
        c, boundaries = original.token_control(a, b, neutral[0])
        require(boundaries['common_prefix_tokens']+boundaries['common_suffix_tokens'] == len(a), 'Control changed an original token')
        require(c[-boundaries['common_suffix_tokens']:] == b[-boundaries['common_suffix_tokens']:], 'Terminal mismatch')
        require(all(t.convert_ids_to_tokens(i) is not None for v in (a, b, c) for i in set(v)), 'Unmapped native token')
        m = {k: old[k] for k in ('key', 'run_id', 'shoe', 'fold', 'mode', 'role', 'agent_name', 'label')}
        m.update(counts=dict(zip(ARMS, map(len, (a, b, c)))), input_hashes=dict(zip(ARMS, map(ids_hash, (a, b, c)))), **boundaries)
        inputs.append([a, b, c]); meta.append(m)
    require(len(meta) == len({tuple(m['key']) for m in meta}) == 160, 'Population changed')
    return inputs, meta, neutral[0]


def extract(out, until, resume):
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM
    require(not out.exists(), 'Choose a new directory')
    out.mkdir(parents=True)
    start = time.monotonic()
    inputs, meta, neutral = prepare()
    require(torch.backends.mps.is_available(), 'MPS required')
    old = load(ROOT/'results/activation-local-20261025-run03/protocol.json')
    protocol = {k: v for k, v in old.items() if k not in ('resume', 'memory_control')}
    protocol.update(declared_before_forward_pass=datetime.now(timezone.utc).isoformat(),
        scope='Post hoc encoding validation with checkpoint-native Qwen2.5 tokenizer/template; fixed local detector design; not native Qwen3-32B reproduction',
        tokenizer='Checkpoint-native Qwen2.5-1.5B-Instruct tokenizer and chat template',
        tokenizer_json_sha256=digest(MODEL/'tokenizer.json'),
        tokenizer_config_sha256=digest(MODEL/'tokenizer_config.json'),
        script_sha256=digest(Path(__file__)), analysis_dependency_sha256=digest(Path(original.__file__)),
        neutral_token_id=neutral, validation_reason='Qwen3 token IDs151667/151668 have no mapping in the cached Qwen2.5 tokenizer; range checking was insufficient',
        checkpoint_rule='Four fresh processes,40 records each, declared before validation inference; identical model/config; clear unoccupied MPS cache each forward',
        original_replay_protocol_sha256=digest(ROOT/'results/activation-local-20261025-run03/protocol.json'),
        constraints='Same cached model/data; no weights downloaded, installs or paid services. Validation supervisor cap1150s; earlier resource-consuming runs under600s; cumulative under1800s')
    require(digest(MODEL/'model.safetensors') == protocol['model_weights_sha256'], 'Weights changed')
    require(digest(MODEL/'config.json') == protocol['model_config_sha256'], 'Model config changed')
    start_row = 0
    acts = np.full((160, 3, 3, 1536), np.nan, dtype=np.float32)
    if resume is not None:
        before = load(resume/'protocol.json')
        require(load(resume/'metadata.json') == meta, 'Resume metadata changed')
        for k in ('script_sha256', 'analysis_dependency_sha256', 'model_weights_sha256', 'tokenizer_json_sha256',
                  'tokenizer_config_sha256', 'probe', 'heads', 'primary', 'split', 'layers_zero_based'):
            require(before[k] == protocol[k], 'Resume changed '+k)
        start_row = load(resume/'progress.json')['completed_rows']
        acts = np.load(resume/'partial-activations.npz', allow_pickle=False)['activations'].copy()
        require(np.isfinite(acts[:start_row]).all() and np.isnan(acts[start_row:]).all(), 'Invalid prefix')
        protocol['resume'] = {'source': str(resume), 'completed_rows': start_row,
                              'checkpoint_sha256': digest(resume/'partial-activations.npz'),
                              'protocol_sha256': digest(resume/'protocol.json')}
    require(start_row < until <= 160 and until-start_row == 40, 'Preserve fixed40-record chunks')
    save(out/'protocol.json', protocol); save(out/'metadata.json', meta)
    torch.manual_seed(0); torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, trust_remote_code=False,
             dtype=torch.float16, attn_implementation='sdpa').to('mps').eval()
    captured, hooks = {}, []
    for layer in LAYERS:
        def capture(module, args, output, index=layer):
            hidden = output[0] if isinstance(output, tuple) else output
            captured[index] = hidden[0, -1].detach().float().cpu().numpy().copy()
        hooks.append(model.model.layers[layer].register_forward_hook(capture))
    timings = []; repeat_difference = None
    try:
        with torch.inference_mode():
            for i in range(start_row, until):
                for arm, ids in enumerate(inputs[i]):
                    require(time.monotonic()-start < 1100, 'Validation cap reached')
                    captured.clear(); tick = time.monotonic()
                    model.model(torch.tensor([ids], dtype=torch.long, device='mps'), use_cache=False, return_dict=True)
                    torch.mps.synchronize()
                    require(set(captured) == set(LAYERS), 'Missing block')
                    value = np.stack([captured[l] for l in LAYERS])
                    require(np.isfinite(value).all(), 'Non-finite activations')
                    acts[i, arm] = value
                    timings.append({'row': i, 'arm': ARMS[arm], 'tokens': len(ids), 'seconds': time.monotonic()-tick})
                    torch.mps.empty_cache()
                if (i+1) % 8 == 0:
                    print(json.dumps({'completed_rows': i+1, 'total_rows': 160, 'seconds_this_process': round(time.monotonic()-start, 2)}), flush=True)
            if until == 160:
                captured.clear()
                model.model(torch.tensor([inputs[0][0]], dtype=torch.long, device='mps'), use_cache=False, return_dict=True)
                torch.mps.synchronize()
                repeat = np.stack([captured[l] for l in LAYERS])
                repeat_difference = float(np.max(np.abs(acts[0, 0]-repeat)))
                require(np.allclose(acts[0, 0], repeat, atol=1e-5, rtol=1e-5), 'Repeat control failed')
                np.save(out/'repeat-vector.npy', repeat)
    finally:
        for h in hooks:
            h.remove()
    np.savez_compressed(out/'partial-activations.npz', activations=acts)
    save(out/'progress.json', {'completed_rows': until, 'elapsed_seconds': time.monotonic()-start})
    save(out/'timings.json', timings)
    save(out/'chunk.json', {'status': 'complete_chunk', 'start_row': start_row, 'until': until,
         'elapsed_seconds': time.monotonic()-start, 'sample_arm_forward_calls': len(timings),
         'mps_driver_allocated_bytes_at_end': torch.mps.driver_allocated_memory()})
    if until == 160:
        require(np.isfinite(acts).all(), 'Incomplete experiment')
        np.savez_compressed(out/'activations.npz', activations=acts)
        save(out/'extraction.json', {'status': 'passed', 'retained_sample_arm_forwards': 480,
             'repeat_validation_forwards': 1, 'repeat_max_abs_difference': repeat_difference,
             'shape': list(acts.shape), 'activations_sha256': digest(out/'activations.npz'),
             'python': sys.version, 'torch': torch.__version__, 'used_token_mappings_checked': True})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('prepare', 'extract', 'analyse'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--until', type=int)
    p.add_argument('--resume', type=Path)
    args = p.parse_args()
    sys.addaudithook(original.offline)
    if args.stage == 'prepare':
        inputs, meta, _ = prepare()
        require(not args.out.exists(), 'Fresh path required')
        save(args.out, {'status': 'passed', 'rows': len(meta), 'metadata': meta,
                       'unmapped_used_ids': 0, 'scope': 'Native tokenizer/template preflight; no forward calls'})
        print('Native-tokenizer preflight passed for160rows')
    elif args.stage == 'extract':
        extract(args.out, args.until, args.resume)
    else:
        require(args.until is None and args.resume is None, 'Extraction arguments not used in analysis')
        original.analyse(args.out)


if __name__ == '__main__':
    main()
