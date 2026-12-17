"""Freeze a development/held-out challenge before compiling or querying the model."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

from decision_memory_benchmark.run import digest, verify_model, write_json

ROOT = Path(__file__).resolve().parents[1]
STAGES = ('development_prepare', 'development_evaluate', 'select',
          'holdout_prepare', 'holdout_evaluate', 'timing', 'report')


def sources():
    folders = ('decision_memory_challenge', 'decision_memory_compiler', 'decision_memory_fast', 'decision_memory_verified',
               'decision_memory', 'decision_memory_benchmark', 'storage_bridge')
    paths = [p for folder in folders for p in (ROOT / folder).glob('*.py')]
    paths += [p for p in (ROOT / 'decision_models/reference').glob('*') if p.is_file()]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def guard(root):
    protocol = json.loads((root / 'protocol.json').read_text())
    if sources() != protocol['source_sha256']:
        raise ValueError('Sources changed after challenge freeze')
    for name, expected in protocol['frozen_files'].items():
        if digest(root / name) != expected: raise ValueError(f'Frozen input changed: {name}')
    archive = json.loads((root / 'measured_source/manifest.json').read_text())
    if archive != protocol['source_sha256']: raise ValueError('Source archive manifest changed')
    for relative, expected in archive.items():
        if digest(root / 'measured_source' / (relative + '.source')) != expected:
            raise ValueError('Archived source changed')
    return protocol


def validate_fast_probe(validation, record_path):
    from decision_memory import execution_policy as base_policy
    from decision_memory_fast import execution_policy as selected_policy
    expected = {'base':base_policy(),'selected':selected_policy(),
                'probe_sha256':digest(ROOT/'decision_memory_fast/native_probe.py')}
    if validation['source_identity'] != expected:raise ValueError('Fast validation runtime sources changed')
    if not all(validation[k] is True for k in ('passed','refcount_plateau_passed','refcount_answers_equal')):
        raise ValueError('Fast runtime native validation must pass before candidate promotion')
    if validation['model_record_sha256'] != digest(record_path):raise ValueError('Probe used another model')
    if len(validation['variants'])!=1 or validation['variants'][0]['dtype']!='bfloat16':raise ValueError('Expected actual BF16 native probe')
    variant=validation['variants'][0]
    if variant['model']!=json.loads(record_path.read_text()):raise ValueError('Probe model record differs')
    if not all(variant[k] is True for k in ('refcount_plateau_passed','refcount_answers_equal')):
        raise ValueError('Native variant validation failed')
    files=sorted([{k:f[k] for k in ('name','bytes','sha256')} for f in variant['model']['files']],key=lambda x:x['name'])
    file_hash=hashlib.sha256(json.dumps(files,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    identity=variant['model_identity']
    if (identity['model_files']!=files or identity['model_files_sha256']!=file_hash
            or identity['parameter_dtypes']!=['mlx.core.bfloat16'] or identity['dtype_policy']!='native'
            or identity['backend_source_sha256']!=digest(ROOT/'storage_bridge/mlx_backend.py')):
        raise ValueError('Native probe identity differs from verified model/backend')
    plateau=variant['plateau'];samples=plateau['samples'];active=[x['active_after_bytes'] for x in samples]
    if (plateau['calls']!=100 or len(samples)!=100 or [x['call'] for x in samples]!=list(range(100))
            or type(plateau['baseline_active_bytes']) is not int or plateau['baseline_active_bytes']<0
            or any(type(x) is not int or x<0 for x in active)
            or plateau['allowed_growth_and_range_bytes']!=1024**2
            or max(active)-plateau['baseline_active_bytes']>1024**2
            or max(active[50:])-min(active[50:])>1024**2
            or plateau['max_active_growth_bytes']!=max(active)-plateau['baseline_active_bytes']
            or plateau['last_50_range_bytes']!=max(active[50:])-min(active[50:])):
        raise ValueError('Native plateau evidence failed fixed bounds')
    return variant['model_identity']


def validate_session_probe(session, record_path, expected_identity):
    from decision_memory_verified.native_probe import source_identity
    if session['source_identity']!=source_identity():raise ValueError('Activated-session native validation sources changed')
    if (not all(session[k] is True for k in ('passed','session_answers_equal','session_plateau_passed','mutation_checks_passed','no_per_query_payload_hash'))
            or session['model_record_sha256']!=digest(record_path) or session['model_identity']!=expected_identity):
        raise ValueError('Activated-session native validation is stale or failed')
    p=session['plateau'];samples=p['samples'];active=[s['active_after_bytes'] for s in samples]
    if (p['calls']!=100 or len(samples)!=100 or [s['call'] for s in samples]!=list(range(100))
            or type(p['baseline_active_bytes']) is not int or p['baseline_active_bytes']<0
            or any(type(x) is not int or x<0 for x in active)
            or p['allowed_growth_and_range_bytes']!=1024**2
            or max(active)-p['baseline_active_bytes']>1024**2 or max(active[50:])-min(active[50:])>1024**2
            or p['max_active_growth_bytes']!=max(active)-p['baseline_active_bytes']
            or p['last_50_range_bytes']!=max(active[50:])-min(active[50:])):
        raise ValueError('Session plateau evidence failed fixed bounds')
    for sample in samples:
        length='short' if sample['call']%2==0 else 'long'
        if sample['length']!=length or sample['answer_sha256']!=session['lengths'][length]['reference_answer_sha256']:
            raise ValueError('Session repeated-answer evidence changed')
    if session['activation_hash_calls']!=2:raise ValueError('Unexpected activation checksum count')
    if set(session['mutations'])!={'same_size_restored_mtime','db_payload_digest'}:raise ValueError('Mutation coverage changed')
    for value in session['mutations'].values():
        if value['two_attempts_failed_closed']!=[True,True] or value['descriptor_closed'] is not True:
            raise ValueError('Mutated snapshot was not rejected')


def freeze(root, record_path, validation_path, session_path):
    from .fixtures import build_dataset
    from .protocol import CANDIDATES, accuracy_plan, timing_plan, parity_ids
    from decision_memory_compiler import compile_memory
    from decision_memory.prompt import TacitChoicePrompt
    from transformers import AutoTokenizer

    record = json.loads(record_path.read_text()); verify_model(record)
    validation = json.loads(validation_path.read_text())
    expected_model_identity=validate_fast_probe(validation,record_path)
    session=json.loads(session_path.read_text())
    validate_session_probe(session,record_path,expected_model_identity)
    dataset, oracle = build_dataset()
    tok = AutoTokenizer.from_pretrained(record['local_path'], local_files_only=True, trust_remote_code=False)
    prompt = TacitChoicePrompt(tok)
    root.mkdir(parents=True)
    shutil.copy2(record_path, root / 'model_record.json')
    shutil.copy2(validation_path, root / 'fast_validation.json')
    shutil.copy2(session_path, root / 'session_validation.json')
    documents = []
    plans, compilation = {}, {}
    for phase in ('development', 'holdout'):
        data = {**{k:v for k,v in dataset.items() if k not in ('cases','memories')},
                'memories': [m for m in dataset['memories'] if m['split'] == phase],
                'cases': [c for c in dataset['cases'] if c['split'] == phase]}
        ids = {c['id'] for c in data['cases']}
        labels = {'schema': 'challenge-scoring-only-v1', 'cases': {k:v for k,v in oracle['cases'].items() if k in ids}}
        if len(labels['cases']) != len(ids): raise ValueError('Missing scoring labels')
        mid = {m['id'] for m in data['memories']}
        if any(c['memory_id'] not in mid for c in data['cases']): raise ValueError('Foreign memory reference')
        compiled = {}
        for memory in data['memories']:
            values = {'raw': {'state_text': memory['state_text'], 'metadata': {'mode':'raw'}, 'trace':[], 'cpu_compile_seconds':0.}}
            for mode in ('canonical','materialized'):
                start = time.perf_counter(); result = compile_memory(memory, mode=mode)
                values[mode] = {**asdict(result), 'cpu_compile_seconds':time.perf_counter()-start}
            for value in values.values():
                value['prefix_tokens'] = len(prompt.prefix_tokens(value['state_text']))
                if value['prefix_tokens'] > 4096: raise ValueError('Challenge memory exceeds frozen 4096-token resource bound')
            compiled[memory['id']] = values
        for suffix, obj in [('inputs',data),('oracle',labels),('compiled',compiled)]:
            name=f'{phase}_{suffix}.json'; write_json(root/name,obj); documents.append(name)
        compilation[phase] = {mid:{k:v['prefix_tokens'] for k,v in values.items()} for mid,values in compiled.items()}
        plans[phase] = accuracy_plan(data,phase)
        if phase == 'holdout':
            plans['timing'] = timing_plan(data); plans['parity_ids'] = parity_ids(data)
    documents += ['model_record.json','fast_validation.json','session_validation.json']
    hashes=sources()
    for relative in hashes:
        target=root/'measured_source'/(relative+'.source');target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/relative,target)
    write_json(root/'measured_source/manifest.json',hashes)
    write_json(root/'protocol.json',{
        'schema':'typed-decision-challenge-v1','source_sha256':hashes,'expected_model_identity':expected_model_identity,
        'frozen_files':{name:digest(root/name) for name in documents},
        'plans':plans,'candidates':CANDIDATES,'prefix_tokens':compilation,
        'selection':'Development correct count descending; NLL ascending; mean prefix tokens ascending; candidate name. Baseline is eligible. Never inspect held-out labels during selection.',
        'split_scope':'Physically separate development and held-out input/oracle files, all frozen before inference. Same six domains, disjoint entities and harder held-out compositions; few correlated memories, not six new unseen domains.',
        'compiler_scope':'Query-independent deterministic typed-record normalization and materialization, computed once from source records/rules. Original source retained for counterfactual questions. Not learned reasoning, free-text parsing, or oracle access.',
        'inference_scope':'Workers read inputs, compiled text and selected configuration; no scoring oracle. Source guards hash oracle bytes without parsing labels.',
        'timing_scope':'All 96 held-out cases, two mirrored method orders, seven methods. API includes per-query guards, disk restore, suffix inference and cleanup. Explicit session activation checksum is timed separately. Caller reset, packing, source audits and scoring excluded. Warm model and filesystem, not cold SSD.',
        'session_integrity_scope':'Opt-in trusted immutable local-file sessions: full checksum on activate, pinned descriptor and path/inode/size/mtime/ctime plus DB identity checked before and after restore. No per-query cryptographic checksum; does not detect silent corruption that preserves all filesystem metadata. No idle KV or byte cache.',
        'memory_scope':'MLX active/peak allocations plus resident weights; no total OS RAM claims. Fast cleanup drops references and clears MLX cache, validated separately for 100 repeated requests.',
        'probability_scope':'Selected-row head returns restricted option probabilities only; full-vocabulary label mass unavailable. Head shape changes are evaluated, not presumed bitwise identical.',
        'failure_policy':'Fail closed on identity, corruption, changed immutable snapshots, native validation or timing-output mismatch. No retuning after held-out outputs.',
    })


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--record',type=Path)
    p.add_argument('--runtime-validation',type=Path)
    p.add_argument('--session-validation',type=Path)
    g=p.add_mutually_exclusive_group();g.add_argument('--freeze-only',action='store_true');g.add_argument('--execute-frozen',action='store_true')
    p.add_argument('--stage',choices=STAGES)
    args=p.parse_args();root=args.output.resolve()
    with (ROOT/'.gpu-suite.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.execute_frozen: guard(root)
        else:
            if root.exists() or not args.record or not args.runtime_validation or not args.session_validation or args.stage:
                p.error('New runs need fresh output, --record and both native validation paths; resuming needs --execute-frozen')
            freeze(root,args.record.resolve(strict=True),args.runtime_validation.resolve(strict=True),args.session_validation.resolve(strict=True))
        if args.freeze_only: print(json.dumps({'stage':'frozen','root':str(root)}));return
        for stage in ([args.stage] if args.stage else STAGES):
            guard(root)
            module='decision_memory_challenge.report' if stage in ('select','report') else 'decision_memory_challenge.worker'
            subprocess.run([sys.executable,'-m',module,'--root',str(root),'--stage',stage],cwd=ROOT,check=True)
            guard(root)


if __name__=='__main__':main()
