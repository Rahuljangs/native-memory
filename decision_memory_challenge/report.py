"""Score development alone, then audit the untouched held-out evaluation."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sqlite3
import statistics

from decision_memory_benchmark.protocol import probability_metrics
from .protocol import (CANDIDATES, canonical_answer, methods, option_order,
                       select_candidate, signature, store_key, accuracy_plan, timing_plan, parity_ids)
from .run import digest, guard, write_json


def read(root,name):return json.loads((root/name).read_text())


def require(ok,message):
    if not ok:raise ValueError(message)


def stats(values):
    require(bool(values) and all(math.isfinite(v) and v>=0 for v in values),'Invalid measurement')
    s=sorted(values)
    return {'n':len(s),'mean':statistics.mean(s),'median':statistics.median(s),
            'p95_nearest_rank':s[math.ceil(.95*len(s))-1],'min':s[0],'max':s[-1]}


def check_payloads(root,payloads):
    for files in payloads.values():
        require(len(files)==1,'Expected one immutable native snapshot')
        for path,meta in files.items():
            p=root/path
            require(p.stat().st_size==meta['bytes'] and digest(p)==meta['sha256'],'Snapshot content changed')


def validate_capture(answer, expected, vocabulary_size):
    checksum,shape=answer['full_probability_sha256'],answer['full_probability_shape']
    if expected:
        require(type(checksum) is str and re.fullmatch('[0-9a-f]{64}',checksum) is not None
                and shape==[vocabulary_size],'Invalid full-vocabulary capture')
    else:require(checksum is None and shape is None,'Unrequested full-vocabulary capture')


def validate_prepared_store(row, reopened, text, tokens, manifest):
    info=row['inspect'];receipt=row['receipt']
    lengths=[len(tokens[i:i+512]) for i in range(0,len(tokens),512)]
    require(receipt['compiled'] is True,'Preparation silently reused a previous snapshot')
    require(receipt['snapshot_id']==info['snapshot_id']==reopened['snapshot_id'],'Reopened snapshot changed')
    require(receipt['memory_tokens']==len(tokens),'Preparation token mismatch')
    require(receipt['operation_lengths']==lengths,'Preparation operation ledger mismatch')
    for view in (info,reopened):
        require(view['state_text']==text and view['token_ids']==tokens,'Prepared text/tokens differ from frozen compiler output')
        require(view['operation_lengths']==lengths,'Reopened operation ledger changed')
        require(view['manifest']==manifest,'Prepared manifest differs from frozen model/reader/tenant policy')
        require(view['inactive_tensor_bytes']==0,'Hidden inactive cache')


def expected_manifest(config, phase, mid, identity, prompt_identity):
    from decision_memory.core import SCHEMA, execution_policy
    from decision_memory.readout import MLXChoiceReadout
    from decision_memory_fast.readout import BoundSelectedReadout, MLXSelectedLabelReadout
    if config['head']=='full':reader=MLXChoiceReadout().identity
    elif config['integrity']=='session':
        from decision_memory_verified import session_readout_identity
        reader=session_readout_identity(config['cleanup'])
    else:reader=BoundSelectedReadout(MLXSelectedLabelReadout(),config['cleanup']).identity
    return {'schema':SCHEMA,'base_identity':identity,'tenant_id':f'{phase}:{mid}',
            'version':store_key(config),'execution_policy':execution_policy(),
            'prompt_identity':prompt_identity,'readout_identity':reader,
            'chunk_size':512,'max_context_tokens':identity['max_context_tokens']}


def validate_activations(root, artifact, prepared):
    from decision_memory_verified.pin import file_identity
    expected={r['store']:r for r in prepared['rows'] if r['config']['integrity']=='session'}
    require(set(artifact['activations'])==set(expected),'Activation coverage mismatch')
    for key,activation in artifact['activations'].items():
        require(type(activation['seconds']) in (int,float) and math.isfinite(activation['seconds']) and activation['seconds']>=0,'Invalid activation time')
        receipt=activation['receipt'];paths=prepared['payloads'][key]
        require(len(paths)==1,'Invalid activated payload count')
        relative,meta=next(iter(paths.items()));path=root/relative
        require(receipt['snapshot_id']==expected[key]['receipt']['snapshot_id'],'Activated wrong snapshot')
        require(receipt['payload_sha256']==meta['sha256'] and receipt['verified_bytes']==meta['bytes'],'Activation checksum/byte mismatch')
        require(receipt['file_identity']==file_identity(path.lstat()),'Activated file identity changed')
        with sqlite3.connect(f'file:{path.parent / "index.sqlite3"}?mode=ro',uri=True) as db:
            row=db.execute('SELECT metadata_sha256 FROM entries WHERE key=?',(receipt['snapshot_id'],)).fetchone()
        require(row is not None and receipt['metadata_sha256']==row[0],'Activated metadata digest changed')


def audit_phase(root,phase,selection=None):
    protocol=guard(root);data=read(root,f'{phase}_inputs.json');labels=read(root,f'{phase}_oracle.json')['cases']
    # Scoring-only independent interpreter, never imported by the inference worker.
    from .oracle import audit_labels
    audit_labels(data,{'cases':labels})
    evaluated=read(root,f'{phase}_evaluate.json');prepared=read(root,f'{phase}_prepare.json')
    cfg=methods(phase,selection);cases={c['id']:c for c in data['cases']}
    require(protocol['plans'][phase]==accuracy_plan(data,phase),'Frozen accuracy plan differs from prespecified policy')
    if phase=='holdout':
        require(protocol['plans']['timing']==timing_plan(data) and protocol['plans']['parity_ids']==parity_ids(data),'Frozen held-out plans differ')
    from .run import validate_fast_probe, validate_session_probe
    model_record=read(root,'model_record.json')
    expected_identity=validate_fast_probe(read(root,'fast_validation.json'),root/'model_record.json')
    validate_session_probe(read(root,'session_validation.json'),root/'model_record.json',expected_identity)
    require(protocol['expected_model_identity']==expected_identity,'Frozen native model identity differs')
    require(expected_identity['dtype_policy']=='native' and expected_identity['parameter_dtypes']==['mlx.core.bfloat16']
            and expected_identity['backend_source_sha256']==protocol['source_sha256']['storage_bridge/mlx_backend.py'],
            'Wrong native backend or model precision')
    from transformers import AutoTokenizer
    from decision_memory.prompt import TacitChoicePrompt
    tokenizer=AutoTokenizer.from_pretrained(model_record['local_path'],local_files_only=True,trust_remote_code=False)
    prompt=TacitChoicePrompt(tokenizer)
    compiled=read(root,f'{phase}_compiled.json')
    vocabulary_size=json.loads((Path(model_record['local_path'])/'config.json').read_text())['vocab_size']
    require(set(labels)==set(cases),'Oracle coverage mismatch')
    for artifact in (evaluated,prepared):
        require(artifact['model_identity']==expected_identity,'Measured model differs from verified native probe')
        require(artifact['protocol_sha256']==digest(root/'protocol.json'),'Protocol identity changed')
        require(artifact['source_sha256']==protocol['source_sha256'],'Measured source identity changed')
        require(artifact['inputs_sha256']==digest(root/f'{phase}_inputs.json'),'Measured inputs changed')
        require(artifact['compiled_sha256']==digest(root/f'{phase}_compiled.json'),'Compiled text changed')
        require(artifact['configs']==cfg,'Unexpected measured configuration')
        if phase=='holdout':require(artifact['selection_sha256']==digest(root/'selection.json'),'Selection changed')
    require(evaluated['model_identity']==prepared['model_identity'],'Model identity changed across restart')
    require(evaluated['pid']!=prepared['pid'] and evaluated['prepare_pid']==prepared['pid'],'No independent restart')
    require(evaluated['prepare_sha256']==digest(root/f'{phase}_prepare.json'),'Preparation evidence changed')
    require(evaluated['payloads_before']==evaluated['payloads_after']==prepared['payloads'],'Snapshot mutation')
    check_payloads(root,prepared['payloads'])
    require(prepared['activations']=={},'Preparation must not hide session activation in compilation')
    validate_activations(root,evaluated,prepared)
    prep={r['store']:r for r in prepared['rows']}
    require(set(prep)==set(prepared['payloads'])==set(evaluated['inspect']),'Store coverage mismatch')
    for key,p in prep.items():
        mid=p['memory_id'];config=p['config']
        require(key==mid+'::'+store_key(config),'Preparation store key mismatch')
        require(any(store_key(config)==store_key(c) for c in cfg.values()),'Unrequested prepared rendering/head')
        text='' if mid=='empty' else compiled[mid][config['rendering']]['state_text']
        tokens=prompt.prefix_tokens(text)
        manifest=expected_manifest(config,phase,mid,expected_identity,prompt.identity)
        validate_prepared_store(p,evaluated['inspect'][key],text,tokens,manifest)
    rows=evaluated['rows'];plan=protocol['plans'][phase]
    require(len(rows)==len(plan),'Missing evaluation rows')
    metrics={name:[] for name in cfg};primary={};tokens={name:[] for name in cfg}
    def validate(value,case,config,rotation,expected_mode=None):
        a=value['answer'];order=option_order(case['options'],config,rotation)
        require(value['semantic_order']==order and a['options']==[case['options'][i] for i in order],'Option remapping changed')
        require(type(a['index']) is int and 0<=a['index']<4 and a['answer']==a['options'][a['index']],'Invalid answer index')
        canonical_answer(a,order)
        require(len(a['label_logits'])==4 and all(math.isfinite(x) for x in a['label_logits']),'Invalid label logits')
        maximum=max(a['label_logits']);e=[math.exp(x-maximum) for x in a['label_logits']];z=math.fsum(e)
        require(all(abs(p-x/z)<1e-10 for p,x in zip(a['probabilities'],e)),'Probabilities are not label softmax')
        require(a['index']==max(range(4),key=lambda i:a['label_logits'][i]),'Tie-breaking changed')
        mode=expected_mode or config['mode'];m=a['memory_tokens'];q=a['input_suffix_tokens']
        require(a['mode']==mode and a['generated_tokens']==0,'Wrong execution mode or generated tokens')
        require(a['state_offset']==m+q and a['processed_tokens']==(q if mode=='disk' else m+q),'Token accounting mismatch')
        require(0<q<=512,'Invalid suffix length')
        key=value['store'];info=evaluated['inspect'][key]
        expected_mid='empty' if config['rendering']=='empty' else case['memory_id']
        require(key==expected_mid+'::'+store_key(config),'Wrong store selected')
        require(m==len(info['token_ids']) and a['snapshot_id']==info['snapshot_id'],'Wrong persisted prefix')
        audit=value['execution_audit']
        require(audit['loads']==(1 if mode=='disk' else 0) and audit['generated_calls']==0,'Unexpected restore or generation')
        require(audit['prefill_lengths']==(info['operation_lengths'] if mode=='replay' else []),'Unexpected prefix computation')
        require(audit['readouts']==[{'start_offset':0 if mode=='full' else m,'input_tokens':m+q if mode=='full' else q,'labels':a['label_token_ids']}],'Unexpected backbone execution')
        if config['head']=='selected':
            require(a['label_mass'] is None and a['full_probability_sha256'] is None,'Selected head invented full-vocabulary evidence')
        else:require(a['label_mass'] is not None and 0<=a['label_mass']<=1,'Invalid label mass')
    for row,item in zip(rows,plan):
        require(all(row[k]==v for k,v in item.items()) and list(row['answers'])==item['order'],'Evaluation plan changed')
        case=cases[row['case_id']]
        for name,value in row['answers'].items():
            validate(value,case,cfg[name],row['rotation'])
            capture=phase=='holdout' and row['rotation']==0 and case['id'] in protocol['plans']['parity_ids'] and name=='baseline'
            validate_capture(value['answer'],capture,vocabulary_size)
            require(row['prompt_audits'][name]['native_prompt_tokens']==value['answer']['state_offset'],'Native prompt token mismatch')
            if row['rotation']==0:
                primary[case['id'],name]=value
                metrics[name].append({**canonical_answer(value['answer'],value['semantic_order']),
                                      'expected_index':labels[case['id']]['expected_index']})
                tokens[name].append(value['answer']['memory_tokens'])
    scored={name:{**probability_metrics(values),'mean_memory_tokens':statistics.mean(tokens[name])} for name,values in metrics.items()}
    expected_parity=[] if phase=='development' else [(cid,name) for cid in protocol['plans']['parity_ids'] for name in ('baseline','optimized')]
    require(sorted((p['case_id'],p['method']) for p in evaluated['parity'])==sorted(expected_parity),'Parity coverage mismatch')
    for p in evaluated['parity']:
        case=cases[p['case_id']];name=p['method'];value=p['replay'];validate(value,case,cfg[name],0,'replay')
        a=primary[case['id'],name]['answer'];b=value['answer']
        validate_capture(b,name=='baseline',vocabulary_size)
        require(all(a[k]==b[k] for k in ('label_logits','probabilities','index','answer')) and p['restricted_exact'],'Native/replay label mismatch')
        if name=='baseline':
            require(a['full_probability_sha256'] is not None and a['full_probability_sha256']==b['full_probability_sha256'] and p['full_vocabulary_exact'],'Native/replay vocabulary mismatch')
    return {'data':data,'labels':labels,'primary':primary,'metrics':scored,'prepared':prepared,'evaluated':evaluated,'configs':cfg}


def choose(root):
    result=audit_phase(root,'development')
    metrics={k:result['metrics'][k] for k in CANDIDATES};selected=select_candidate(metrics)
    return {'schema':'development-only-selection-v1','selected':selected,'config':CANDIDATES[selected],
            'candidate_metrics':metrics,'development_evaluate_sha256':digest(root/'development_evaluate.json'),
            'development_oracle_sha256':digest(root/'development_oracle.json'),
            'criterion':'correct desc, NLL asc, mean prefix tokens asc, candidate name',
            'holdout_labels_used':False}


def summarize(root):
    protocol=guard(root);selected=read(root,'selection.json')
    require(selected==choose(root),'Selection is not the prescribed development-only choice')
    result=audit_phase(root,'holdout',selected['selected'])
    data,labels,primary=result['data'],result['labels'],result['primary']
    evaluated,prepared=result['evaluated'],result['prepared']
    timing=read(root,'timing.json')
    for k in ('model_identity','protocol_sha256','source_sha256','inputs_sha256','compiled_sha256','selection_sha256','prepare_sha256','prepare_pid','configs'):
        require(timing[k]==evaluated[k],f'Timing identity changed: {k}')
    require(timing['pid'] not in (prepared['pid'],evaluated['pid']),'Timing must run in a third process')
    require(timing['evaluate_sha256']==digest(root/'holdout_evaluate.json'),'Captured references changed')
    require(timing['payloads_before']==timing['payloads_after']==prepared['payloads'],'Timed snapshot mutation')
    validate_activations(root,timing,prepared)
    require(len(timing['rows'])==len(protocol['plans']['timing']),'Missing timing rows')
    warm_methods=protocol['plans']['timing'][0]['order']
    warm_expected={(domain,name) for domain in {c['domain'] for c in data['cases']} for name in warm_methods}
    require(len(timing['warmups'])==len(warm_expected) and
            {(v['domain'],v['method']) for v in timing['warmups']}==warm_expected,'Warmup coverage mismatch')
    for warm in timing['warmups']:
        case=next(c for c in data['cases'] if c['domain']==warm['domain'])
        ref=primary[case['id'],warm['method']]
        require(signature(warm['answer'])==signature(ref['answer']) and warm['semantic_order']==ref['semantic_order'],'Warmup output changed')
        require(warm['execution_audit'] is None and warm['memory_metrics'] is None,'Warmup was instrumented')
        validate_capture(warm['answer'],False,0)
    durations={};peaks={};active_delta={};pairs=[]
    for row,item in zip(timing['rows'],protocol['plans']['timing']):
        require(all(row[k]==v for k,v in item.items()) and list(row['answers'])==item['order'],'Timing order changed')
        for name,value in row['answers'].items():
            reference=primary[row['case_id'],name]
            require(value['semantic_order']==reference['semantic_order'] and value['store']==reference['store'],'Timed routing changed')
            require(signature(value['answer'])==signature(reference['answer']),'Timed output changed')
            validate_capture(value['answer'],False,0)
            require(value['execution_audit'] is None,'Timing unexpectedly instrumented')
            seconds=value['seconds_api'];require(math.isfinite(seconds) and seconds>0,'Invalid elapsed time')
            mem=value['memory_metrics'];require(all(type(x) is int and x>=0 for x in mem.values()),'Invalid allocation')
            require(mem['peak_bytes']>=max(mem['active_before_bytes'],mem['active_after_bytes']),'Invalid memory peak')
            durations.setdefault(name,[]).append(seconds);peaks.setdefault(name,[]).append(mem['peak_bytes'])
            active_delta.setdefault(name,[]).append(mem['active_after_bytes']-mem['active_before_bytes'])
        pairs.append({'case_id':row['case_id'],'repetition':row['repetition'],
                      'baseline_seconds':row['answers']['baseline']['seconds_api'],
                      'optimized_seconds':row['answers']['optimized']['seconds_api'],
                      'no_memory_fast_seconds':row['answers']['no_memory_fast']['seconds_api']})
    groups={}
    for key in ('domain','category'):
        groups[key]={}
        for group in sorted({c[key] for c in data['cases']}):
            members=[c for c in data['cases'] if c[key]==group]
            groups[key][group]={name:probability_metrics([
                {**canonical_answer(primary[c['id'],name]['answer'],primary[c['id'],name]['semantic_order']),
                 'expected_index':labels[c['id']]['expected_index']} for c in members]) for name in result['configs']}
    failures=[];quality_pairs={'both_correct':0,'optimized_only':0,'baseline_only':0,'both_wrong':0}
    for case in data['cases']:
        y=labels[case['id']]['expected_index'];bs=canonical_answer(primary[case['id'],'baseline']['answer'],primary[case['id'],'baseline']['semantic_order'])['predicted_index'];opt=canonical_answer(primary[case['id'],'optimized']['answer'],primary[case['id'],'optimized']['semantic_order'])['predicted_index']
        quality_pairs['both_correct' if bs==y and opt==y else 'optimized_only' if opt==y else 'baseline_only' if bs==y else 'both_wrong']+=1
        if opt!=y:failures.append({'case_id':case['id'],'domain':case['domain'],'category':case['category'],'expected':case['options'][y],'actual':case['options'][opt],'baseline_correct':bs==y})
    robustness={name:{'comparisons':0,'changed_decisions':0,'probability_tv':[]} for name in ('baseline','optimized')}
    for row in evaluated['rows']:
        if row['rotation']==0:continue
        for name,value in row['answers'].items():
            a=canonical_answer(value['answer'],value['semantic_order']);ref=primary[row['case_id'],name];b=canonical_answer(ref['answer'],ref['semantic_order'])
            r=robustness[name];r['comparisons']+=1;r['changed_decisions']+=a['predicted_index']!=b['predicted_index'];r['probability_tv'].append(.5*sum(abs(x-y) for x,y in zip(a['probabilities'],b['probabilities'])))
    for value in robustness.values():value['probability_tv']=stats(value['probability_tv'])
    if result['configs']['optimized']['ordering']=='sorted':require(robustness['optimized']['probability_tv']['max']==0,'Canonical option order not invariant')
    head_diffs=[]
    for case in data['cases']:
        a=primary[case['id'],'baseline']['answer'];b=primary[case['id'],'head_only']['answer'];c=primary[case['id'],'raw_fast']['answer']
        require(all(b[k]==c[k] for k in ('label_logits','probabilities','index')),'Cleanup changed numerical answers')
        optimized=primary[case['id'],'optimized']['answer'];recheck=primary[case['id'],'optimized_recheck']['answer']
        require(all(optimized[k]==recheck[k] for k in ('label_logits','probabilities','index')),'Activated verification changed numerical answers')
        head_diffs.append({'case_id':case['id'],'same_logits':a['label_logits']==b['label_logits'],'same_choice':a['index']==b['index'],
                           'max_abs_logit_difference':max(abs(x-y) for x,y in zip(a['label_logits'],b['label_logits']))})
    durations={k:stats(v) for k,v in durations.items()}
    known={}
    for name in result['configs']:
        known[name]={}
        for flag,label in ((True,'answerable'),(False,'unknown')):
            subset=[c for c in data['cases'] if labels[c['id']]['answerable']==flag]
            known[name][label]=probability_metrics([{**canonical_answer(primary[c['id'],name]['answer'],primary[c['id'],name]['semantic_order']),'expected_index':labels[c['id']]['expected_index']} for c in subset])
    return {'schema':'challenge-audit-v1','audit_passed':True,'selection':selected,
            'counts':{'development_cases':48,'holdout_cases':len(data['cases']),'holdout_memories':len(data['memories']),
                      'development_accuracy_calls':sum(len(x['order']) for x in protocol['plans']['development']),
                      'holdout_accuracy_calls':sum(len(x['order']) for x in protocol['plans']['holdout']),
                      'additional_replay_calls':len(evaluated['parity']),'timing_calls':sum(len(x['order']) for x in protocol['plans']['timing'])},
            'primary_metrics':result['metrics'],'by_domain':groups['domain'],'by_category':groups['category'],
            'answerability':known,'paired_quality':quality_pairs,'optimized_failures':failures,
            'order_sensitivity':robustness,'head_comparison':head_diffs,
            'timing_seconds':durations,'peak_mlx_bytes':{k:stats(v) for k,v in peaks.items()},
            'active_after_minus_before_bytes':{k:{'min':min(v),'max':max(v),'mean':statistics.mean(v)} for k,v in active_delta.items()},
            'activation_seconds':{key:value['seconds'] for key,value in timing['activations'].items()},
            'paired_timing':pairs,'baseline_over_optimized_time_ratio':durations['baseline']['mean']/durations['optimized']['mean'],
            'optimized_over_native_fast_ratio':durations['optimized']['mean']/durations['no_memory_fast']['mean'],
            'raw_sha256':{f:digest(root/f) for f in ('development_prepare.json','development_evaluate.json','selection.json','holdout_prepare.json','holdout_evaluate.json','timing.json')},
            'limits':['Synthetic structured records with six correlated held-out worlds, not industrial validation.',
                      'Compiler performs explicit symbolic work once, not learned model reasoning or unrestricted text understanding.',
                      'Restricted-label probabilities lack full-vocabulary label mass; no general calibration claim.',
                      'Warm storage/model timings; MLX allocation is not total OS memory.'],
            }


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--stage',choices=('select','report'),required=True)
    args=p.parse_args();root=args.root.resolve(strict=True);path=root/('selection.json' if args.stage=='select' else 'summary.json')
    if path.exists():raise ValueError('Refusing to overwrite completed scoring evidence')
    result=choose(root) if args.stage=='select' else summarize(root)
    write_json(path,result)
    print(json.dumps({'stage':args.stage,'selected':result.get('selected',result.get('selection',{}).get('selected')),
                      'audit_passed':result.get('audit_passed'),'metrics':result.get('primary_metrics')}),flush=True)


if __name__=='__main__':main()
