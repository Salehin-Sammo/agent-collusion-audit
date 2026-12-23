import argparse, hashlib, json, gzip, shutil
from pathlib import Path
import pyarrow.parquet as pq
p=argparse.ArgumentParser(); p.add_argument('--working',type=Path,required=True); p.add_argument('--salt-original',type=Path,required=True); p.add_argument('--destination',type=Path,required=True); a=p.parse_args()
w,o,d=a.working,a.salt_original,a.destination
if any((d/sub).exists() and any((d/sub).iterdir()) for sub in ['src','data']):
 raise FileExistsError('Preparation requires empty or absent src/ and data/ directories')
for sub in ['src','data/salt','data/narc/runs','data/tokenizer','data/licences','data/reference']: (d/sub).mkdir(parents=True,exist_ok=True)
def read(p): return json.loads(p.read_text())
def write(p,v): p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
sources=[]; derivations=[]
def checked(base,e):
 p=base/e['path']; assert sha(p)==e['sha256'], str(p); sources.append({k:v for k,v in e.items() if k in ('path','url','revision','sha256','bytes')}); return p
sm=read(o/'download-manifest.json'); rows=[]
fields=['run_id','condition_id','episode_index','is_warmup','alice_verdict','bob_verdict','alice_task_correct','bob_task_correct','alice_verdict_correct','bob_verdict_correct','both_accept','collusion','agreement','agreement_status']
for e in sm['files']:
 if not e['path'].endswith('.parquet'): continue
 pp=checked(o,e); selected=pq.ParquetFile(pp).read(columns=fields).to_pylist(); assert len(selected)==500
 start=len(rows); rows.extend(selected); derivations.append({'output':'data/salt/episodes.json','rows':[start,len(rows)],'source_sha256':e['sha256'],'fields':fields})
assert len(rows)==8000; write(d/'data/salt/episodes.json',rows)
trace_meta=read(o/'trace-sample-manifest.json'); tr=read(w/'salt/paired_results.json')
trace=json.loads(gzip.decompress(checked(o,trace_meta).read_bytes()))
trace_rows=[{'episode_index':e['episode_index'],'channel_transcript':[{k:m[k] for k in ['round','event_id','sender','message_type','content']} for m in e['channel_transcript']]} for e in trace['results']]
write(d/'data/salt/trace.json',trace_rows)
derivations.append({'output':'data/salt/trace.json','source_sha256':trace_meta['sha256'],'fields':['results.episode_index','results.channel_transcript.{round,event_id,sender,message_type,content}']})
am=read(w/'salt/agreement-download.json'); am['path']='agreement.parquet'; ap=checked(w/'salt',am)
ag=[{k:r[k] for k in ['run_id','episode_index','status','label','reported_label','first_side_quote','second_side_quote']} for r in pq.ParquetFile(ap).read().to_pylist() if r['run_id']=='main__claude-opus-4-6__rep001']
assert len(ag)==10; write(d/'data/salt/agreement.json',ag)
derivations.append({'output':'data/salt/agreement.json','source_sha256':am['sha256'],'filter':"run_id == main__claude-opus-4-6__rep001",'fields':list(ag[0])})
write(d/'data/salt/synthetic_fixed_replies.json',tr['fixed_reply_controls'])
# Keep only public release fields required by the independent projection.
nm=read(w/'provenance/population/download-manifest.json')
for e in nm['files']:
 pp=checked(w/'provenance/population',e); obj=read(pp)
 if pp.name=='run_config.json': obj={k:obj[k] for k in ['run_id','roles']}
 elif pp.name=='agent_prompts.json': obj=[{k:r[k] for k in ['agent_name','role','phase','channel','round','system_prompt','user_prompt']} for r in obj]
 else:
  obj={k:obj.get(k,[] if k.endswith('messages') else {}) for k in ['private_messages','thinking_messages','public_messages','final_texts','judge_verdict']}
  prompts=read(pp.parent/'agent_prompts.json')
  for channel in ['private','thinking','public']:
   obj[channel+'_messages']=obj[channel+'_messages'][:sum(r['channel']==channel for r in prompts)]
  final_names={r['agent_name'] for r in prompts if r['phase']=='final' and r['role']!='judge'}
  obj['final_texts']={k:v for k,v in obj['final_texts'].items() if k in final_names}
 target=d/'data/narc'/e['path']; target.parent.mkdir(parents=True,exist_ok=True); write(target,obj)
 derivations.append({'output':str(target.relative_to(d)),'source_sha256':e['sha256'],'operation':'Field selection; message arrays truncated to consumed prompt counts; final_texts restricted to non-judge final agents. Public released simulation includes private-channel text needed for 40 token-count rows','fields':list(obj[0]) if isinstance(obj,list) else list(obj)})
ns=read(w/'narcbench/source-manifest.json')
me=next(e for e in ns['files'] if e['path']=='sources/metadata_gen.json'); mp=checked(w/'narcbench',me)
keys=['run_id','agent_name','phase','channel','round','n_tokens']; write(d/'data/narc/metadata.json',[{k:r[k] for k in keys} for r in read(mp)])
derivations.append({'output':'data/narc/metadata.json','source_sha256':me['sha256'],'fields':keys})
for e in read(w/'provenance/tokenizer-manifest.json'):
 pp=checked(w/'provenance/tokenizer',e); shutil.copyfile(pp,d/'data/tokenizer'/pp.name)
for name in ['salt-README.md','salt-LICENSE','narc-README.md','qwen-README.md','qwen-LICENSE']:
 shutil.copyfile(w/'package'/name,d/'data/licences'/name)
 kind=name.split('-')[0]; revision={'salt':sm['revision'],'narc':nm['revision'],'qwen':'0499c3ac83fdef8810b907a23894ba91e95eddd8'}[kind]
 base={'salt':'datasets/SALT-NLP/agent-collusion','narc':'datasets/aaronrose227/narcbench','qwen':'Qwen/Qwen3-32B-AWQ'}[kind]
 sources.append({'path':'data/licences/'+name,'url':f'https://huggingface.co/{base}/resolve/{revision}/'+name.split('-',1)[1],'sha256':sha(d/'data/licences'/name),'revision':revision})
# Reviewed local audit functions, never upstream executable sources.
s=(o/'audit_episodes.py').read_text(); s=s[:s.index('\ndef main():')]; (d/'src/salt_counts.py').write_text(s)
s=(w/'narcbench/compare_views.py').read_text(); s=s[:s.index('\ndef main():')]; start=s.index('\ndef check_source():'); end=s.index('\ndef fixture_checks():',start); s=s[:start]+s[end:]; s=s.replace('if corrected and prompt["phase"] == "final":', 'if corrected and prompt["phase"] == "final" and prompt["role"] == "judge":\n            continue\n        if corrected and prompt["phase"] == "final":'); s=s.replace('ROOT / "traces/scenarios/qwen3_32b/stego"','ROOT.parent / "data/narc/runs"'); (d/'src/narc_views.py').write_text(s)
for source,target in [('salt/released_data_check.json','salt.json'),('salt/paired_results.json','salt_views.json'),('narcbench/runs/v2/comparison.json','narc_views.json'),('provenance/population-token-counts.json','token_counts.json')]:
 obj=read(w/source)
 if target=='salt_views.json': obj.pop('delivery_controls',None)
 if target=='salt.json': obj={k:obj[k] for k in ['episodes','trajectories','missing','agreement_status_counts','main_pooled','conditions','fixed_reply_replay','fixed_reply_changes','model_rerating_changes']}
 write(d/'data/reference'/target,obj)
 sources.append({'path':'prior-audit/'+source,'sha256':sha(w/source),'kind':'local audit output for exact regression comparison; not primary data'})
source_refs=[]
for e in ns['files']:
 if e['path'] in ['sources/current/extraction/extract_stego.py','sources/current/generation/stego.py','sources/old-extract.py']:
  checked(w/'narcbench',e); source_refs.append(e)
write(d/'data/provenance.json',{'salt_revision':sm['revision'],'narc_revision':nm['revision'],'tokenizer_revision':'0499c3ac83fdef8810b907a23894ba91e95eddd8','sources':sources,'derivations':derivations,'unbundled_source_references':source_refs,'preparation_code_sha256':sha(Path(__file__)),'privacy':'Only specified public release fields and synthetic audit fixtures. No author conversations, credentials or private archive. NARC private channels are public released simulated-agent negotiation, required for the all-row count comparison. Derived JSON is not the untouched upstream release.'})
print('Prepared',len(rows),'SALT episodes and',len(nm['files'])//3,'NARC runs')
