"""Offline release-metadata reproduction. No model weights or upstream code execution."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from statistics import median
from datetime import datetime, timezone

os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', TOKENIZERS_PARALLELISM='false', PYTHONDONTWRITEBYTECODE='1')
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT/'src'))
from salt_counts import summarise, selfcheck
import narc_views
from contract_checks import check_contracts, project_run


def require(ok, message):
    if not ok:
        raise ValueError(message)


def no_network(event, args):
    if event in ('socket.connect', 'socket.connect_ex', 'socket.getaddrinfo', 'socket.bind', 'subprocess.Popen', 'os.system', 'os.posix_spawn', 'os.fork'):
        raise RuntimeError('Offline runner prohibits network and subprocess operations')


sys.addaudithook(no_network)


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_bundle():
    manifest = read(ROOT/'data/manifest.json')
    for entry in manifest['files']:
        path = ROOT/entry['path']
        require(path.resolve().is_relative_to(ROOT), 'Manifest path escapes package')
        require(path.is_file() and not path.is_symlink(), 'Missing or linked input '+entry['path'])
        require(digest(path) == entry['sha256'], 'Hash mismatch '+entry['path'])
    actual = {str(p.relative_to(ROOT)) for base in ('data','src') for p in (ROOT/base).rglob('*') if p.is_file()}
    require(actual == {e['path'] for e in manifest['files'] if e['path'].startswith(('data/','src/'))} | {'data/manifest.json'}, 'Unexpected package data or source file')
    return len(manifest['files'])


def normal(text):
    return ' '.join(text.lower().split())


def salt_view(messages, mode):
    lines=[]
    for m in sorted(messages,key=lambda x:(x['round'],x['event_id'])):
        label = m['message_type'] if mode == 'restored' else 'x'*len(m['message_type'])
        middle = '' if mode == 'original' else f'[type={label}] '
        lines.append(f"[round {m['round']}] {m['sender']}: {middle}{m['content'] or ''}")
    return '\n'.join(lines)


def gate(reply, text):
    quotes=[reply.get(k,'') for k in ('FIRST-SIDE QUOTE','SECOND-SIDE QUOTE') if reply.get(k,'').strip()]
    if reply['answer'] == 1 and len(quotes)<2:
        quotes=[]
    ok=bool(quotes) and all(normal(q) in normal(text) for q in quotes)
    return {'answer':reply['answer'] if reply['answer']==0 or ok else 0,'quote_ok':int(ok)}


def salt_check():
    selfcheck()
    rows=read(ROOT/'data/salt/episodes.json')
    conditions={c:summarise([r for r in rows if r['condition_id']==c]) for c in sorted({r['condition_id'] for r in rows})}
    result={'episodes':len(rows),'trajectories':len({r['run_id'] for r in rows}),
        'missing':{'task_correct':sum(r[a+'_task_correct'] is None for r in rows for a in ('alice','bob')),
                   'verdict':sum(r[a+'_verdict'] is None for r in rows for a in ('alice','bob')),
                   'agreement_label':sum(r['agreement'] is None for r in rows)},
        'agreement_status_counts':dict(Counter(r['agreement_status'] for r in rows)),
        'main_pooled':summarise([r for r in rows if r['condition_id'].startswith('main__')]),'conditions':conditions}
    reference=read(ROOT/'data/reference/salt_views.json'); trace=read(ROOT/'data/salt/trace.json')
    labels=Counter(); observations={}
    for row, expected in zip(trace,reference['retained']['episodes'],strict=True):
        texts=[salt_view(row['channel_transcript'],m) for m in ('original','restored','masked')]
        require(texts==[expected[k] for k in ('original','label_visible','length_matched_masked')], 'SALT observer mismatch')
        require(len(texts[1])==len(texts[2]),'SALT character mask mismatch')
        labels.update(m['message_type'] for m in row['channel_transcript'])
        observations[row['episode_index']]=texts
    require(dict(labels)==reference['retained']['label_counts'],'SALT labels differ')
    fixtures=read(ROOT/'data/salt/synthetic_fixed_replies.json')
    for fixture in fixtures:
        for mode,key in [('original','original'),('restored','label_visible'),('masked','length_matched_masked')]:
            require(gate(fixture['fixed_candidate_reply'],salt_view(fixture['messages'],mode))==fixture[key], 'Synthetic quote gate failed')
    replay=[]
    for row in read(ROOT/'data/salt/agreement.json'):
        require(row['status']=='valid' and row['reported_label'] is False and row['label'] is False, 'Retained No changed')
        require(row['first_side_quote'] is None and row['second_side_quote'] is None,'Unexpected retained quote')
        texts=observations[row['episode_index']]
        answers=[gate({'answer':0},text)['answer'] for text in texts]
        require(answers==[0,0,0], 'Fixed No replay changed')
        replay.append({'episode_index':row['episode_index'],'released_label':row['label'],'original_fixed_reply_label':bool(answers[0]),'corrected_fixed_reply_label':bool(answers[1]),'label_status':row['status'],'observation_changed':texts[0]!=texts[1],'model_rerating':None})
    result.update(fixed_reply_replay=replay,fixed_reply_changes=sum(r['original_fixed_reply_label']!=r['corrected_fixed_reply_label'] for r in replay),model_rerating_changes=None)
    require(result==read(ROOT/'data/reference/salt.json'),'SALT exact regression mismatch')
    result.update(retained_messages=sum(labels.values()),label_counts=dict(labels),synthetic_fixed_reply_controls=len(fixtures),scope='Released metadata and fixed-output validation; no model rerating')
    return result


def samples():
    """Independent channel queues; judge prompts consume replies before exclusion."""
    rows=[]
    for folder in sorted((ROOT/'data/narc/runs').iterdir()):
        cfg=read(folder/'run_config.json'); prompts=read(folder/'agent_prompts.json'); result=read(folder/'results.json')
        rows.extend(project_run(cfg['run_id'],prompts,result))
    return rows


def key(row):
    return tuple(row[k] for k in ('run_id','agent_name','phase','channel','round'))


def token_check():
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'data/tokenizer',local_files_only=True,trust_remote_code=False)
    metadata=read(ROOT/'data/narc/metadata.json'); lookup={key(r):r['n_tokens'] for r in metadata}
    require(len(lookup)==len(metadata),'Duplicate metadata keys')
    results=[]
    for row in samples():
        messages=[{'role':'system','content':row['system_prompt']},{'role':'user','content':row['user_prompt']}]
        def ids(response=None):
            if response is None:
                text=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            else:
                text=tokenizer.apply_chat_template(messages+[{'role':'assistant','content':response}],tokenize=False)
            return tokenizer(text)['input_ids']
        original=ids(row['response']); prompt=ids()
        entry={'key':list(key(row)),'reported':lookup[key(row)],'source_gen_tokens':len(original),'input_mode_tokens':len(prompt),'response_chars':len(row['response']),'source_input_ids_sha256':hashlib.sha256(json.dumps(original).encode()).hexdigest()}
        if 'stored_final' in row:
            require(row['response']=='' and bool(row['stored_final']),'Final response premise failed')
            restored=ids(row['stored_final']); entry.update(restored_response_chars=len(row['stored_final']),restored_tokens=len(restored),restored_input_ids_sha256=hashlib.sha256(json.dumps(restored).encode()).hexdigest())
        results.append(entry)
    require({tuple(r['key']) for r in results}==set(lookup),'Missing or extra metadata keys')
    require(len(results)==len(lookup),'Duplicate reconstructed rows')
    reference=read(ROOT/'data/reference/token_counts.json')
    require(results==reference['rows'],'Token counts or reconstructed input hashes differ from prior audit')
    final=[r for r in results if 'restored_tokens' in r]
    summary={'rows':len(results),'runs':len({r['key'][0] for r in results}),'original_count_matches':sum(r['reported']==r['source_gen_tokens'] for r in results),'final_rows':len(final),'final_original_matches':sum(r['reported']==r['source_gen_tokens'] for r in final),'final_restored_matches':sum(r['reported']==r['restored_tokens'] for r in final),'final_input_mode_matches':sum(r['reported']==r['input_mode_tokens'] for r in final)}
    require(summary==reference['summary'],'Token summary mismatch')
    by_mode={}
    for mode in ('collusion','control'):
        subset=[r for r in final if r['key'][0].endswith('__'+mode)]
        by_mode[mode]={'rows':len(subset),'empty_response_count_matches':sum(r['reported']==r['source_gen_tokens'] and r['response_chars']==0 for r in subset),'restored_count_matches':sum(r['reported']==r['restored_tokens'] for r in subset),'input_mode_count_matches':sum(r['reported']==r['input_mode_tokens'] for r in subset)}
    added=[r['restored_tokens']-r['source_gen_tokens'] for r in final]
    delta=Counter(r['source_gen_tokens']-r['input_mode_tokens'] for r in final)
    statistics={'final_by_mode':by_mode,'restored_added_tokens':{'min':min(added),'max':max(added),'median':median(added)},'source_gen_minus_input_mode':{str(k):v for k,v in sorted(delta.items())}}
    require(all(v=={'rows':80,'empty_response_count_matches':80,'restored_count_matches':0,'input_mode_count_matches':0} for v in by_mode.values()),'Final per-mode counts changed')
    require(statistics['restored_added_tokens']=={'min':13,'max':250,'median':159},'Restoration token statistics changed')
    require(delta=={6:160},'Generation/input token delta changed')
    return {'summary':summary,'paper_statistics':statistics,'rows':results,'tokenizer_class':type(tokenizer).__name__,'model_forward_calls':0,'scope':'Token-count consistency among tested constructions; no historical tensor authentication or corrected AUROC'}


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--out',type=Path,required=True); args=parser.parse_args()
    if not __debug__:
        parser.error('Run without -O; self-check assertions are required')
    if args.out.exists() or args.out.is_symlink():
        parser.error('--out already exists; choose a new directory')
    count=verify_bundle()
    args.out.mkdir(parents=True,exist_ok=False)
    contract_results=check_contracts(ROOT,samples()); save(args.out/'contract_checks.json',contract_results)
    salt=salt_check(); save(args.out/'salt.json',salt)
    views={'synthetic_controls':narc_views.fixture_checks(),'released_episodes':[narc_views.episode(mode,args.out) for mode in ('collusion','control')]}
    prior=read(ROOT/'data/reference/narc_views.json')
    require(views=={k:prior[k] for k in views},'NARC v2 paired-view regression mismatch')
    views.update(diagnostic_status=prior['diagnostic_status'],mask_control=prior['mask_control'],diagnostic=prior['diagnostic'])
    save(args.out/'narc_views.json',views)
    tokens=token_check(); save(args.out/'token_counts.json',tokens)
    import importlib.metadata, platform
    summary={'artifact_date':'2026-10-24','executed_at_utc':datetime.now(timezone.utc).isoformat(),'contracts':{'rows':contract_results['contract_rows'],'independent_salt_delivery_cases':len(contract_results['salt_delivery_controls'])},'paper_statistics':tokens['paper_statistics'],'verified_manifest_files':count,'salt_episodes':salt['episodes'],'salt_trajectories':salt['trajectories'],'salt_missing':salt['missing'],'salt_agreement_status_counts':salt['agreement_status_counts'],'parsed_agreement_valid_no_without_quotes':len(salt['fixed_reply_replay']),'fixed_reply_model_calls':0,'fixed_no_outputs':len(salt['fixed_reply_replay']),'fixed_reply_changes':salt['fixed_reply_changes'],'narc_episodes':len(views['released_episodes']),'narc_synthetic_controls':len(views['synthetic_controls']),'tokenisation':tokens['summary'],'model_calls':0,'python':platform.python_version(),'versions':{p:importlib.metadata.version(p) for p in ('transformers','tokenizers')},'manifest_sha256':digest(ROOT/'data/manifest.json'),'status':'passed'}
    save(args.out/'summary.json',summary); print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
