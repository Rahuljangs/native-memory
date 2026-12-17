"""Native workers read only frozen inputs/compiled text, never scoring labels."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--stage',choices=('development_prepare','development_evaluate','holdout_prepare','holdout_evaluate','timing'),required=True)
    args=p.parse_args();root=args.root.resolve(strict=True)
    from .run import guard, digest, verify_model, write_json
    from .protocol import methods, store_key, option_order
    protocol=guard(root)
    destination=root/(args.stage+'.json')
    if destination.exists():raise ValueError('Refusing to overwrite completed evidence')
    phase='development' if args.stage.startswith('development') else 'holdout'
    data=json.loads((root/f'{phase}_inputs.json').read_text())
    compiled=json.loads((root/f'{phase}_compiled.json').read_text())
    selection=None
    if phase=='holdout':
        selection_record=json.loads((root/'selection.json').read_text())
        if selection_record['development_evaluate_sha256']!=digest(root/'development_evaluate.json'):
            raise ValueError('Development evidence changed after selection')
        selection=selection_record['selected']
    configs=methods(phase,selection)
    record=json.loads((root/'model_record.json').read_text());verify_model(record)
    from decision_memory import DecisionMemory
    from decision_memory_fast import SelectedLabelMemory
    from decision_memory_verified import SessionVerifiedMemory
    from storage_bridge.mlx_backend import MLXBackend
    from mlx_lm.utils import maybe_set_recommended_wired_limit
    import mlx.core as mx
    import numpy as np

    previous_limit=maybe_set_recommended_wired_limit();backend=None;memories={}
    try:
        begin=time.perf_counter();backend=MLXBackend(record['local_path'],dtype='native',chunk_size=512)
        common={'schema':'challenge-native-results-v1','stage':args.stage,'phase':phase,'pid':os.getpid(),
                'model_startup_seconds':time.perf_counter()-begin,'model_identity':backend.identity,
                'protocol_sha256':digest(root/'protocol.json'),'source_sha256':protocol['source_sha256'],
                'inputs_sha256':digest(root/f'{phase}_inputs.json'),
                'compiled_sha256':digest(root/f'{phase}_compiled.json'),
                'selection_sha256':digest(root/'selection.json') if phase=='holdout' else None,
                'mlx_active_after_load_bytes':mx.get_active_memory(),'configs':configs}
        print(json.dumps({'stage':args.stage,'loaded':True,'pid':os.getpid()}),flush=True)
        specs={m['id']:m for m in data['memories']};cases={c['id']:c for c in data['cases']}
        stores={};construction={};activations={}
        for cfg in configs.values():
            mids=['empty'] if cfg['rendering']=='empty' else list(specs)
            for mid in mids:
                key=mid+'::'+store_key(cfg)
                if key in stores:continue
                text='' if mid=='empty' else compiled[mid][cfg['rendering']]['state_text']
                directory=root/'stores'/phase/mid/store_key(cfg)
                constructor=DecisionMemory if cfg['head']=='full' else (SessionVerifiedMemory if cfg['integrity']=='session' else SelectedLabelMemory)
                kwargs={} if cfg['head']=='full' else {'cleanup_policy':cfg['cleanup']}
                start=time.perf_counter()
                memories[key]=constructor(backend,directory,1024**3,tenant_id=f'{phase}:{mid}',version=store_key(cfg),**kwargs)
                construction[key]=time.perf_counter()-start
                if cfg['integrity']=='session' and not args.stage.endswith('_prepare'):
                    start=time.perf_counter();receipt=memories[key].activate()
                    activations[key]={'seconds':time.perf_counter()-start,'receipt':asdict(receipt)}
                stores[key]={'text':text,'directory':str(directory.relative_to(root)), 'config':cfg, 'memory_id':mid}
        common['activations']=activations

        def payloads():
            return {key:{str(f.relative_to(root)):{'sha256':digest(f),'bytes':f.stat().st_size}
                         for f in sorted((root/value['directory']).glob('*.safetensors'))}
                    for key,value in stores.items()}

        if args.stage.endswith('_prepare'):
            rows=[]
            for key,spec in stores.items():
                backend.release_memory();mx.reset_peak_memory();start=time.perf_counter()
                receipt=memories[key].compile(spec['text']);backend.synchronize()
                row={'store':key,'memory_id':spec['memory_id'],'config':spec['config'],
                     'construction_seconds':construction[key], 'compile_and_save_seconds':time.perf_counter()-start,
                     'peak_mlx_bytes':mx.get_peak_memory(),'receipt':asdict(receipt),
                     'inspect':memories[key].inspect()}
                rows.append(row)
                write_json(root/f'partial_{args.stage}.json',{**common,'rows':rows})
                print(json.dumps({'stage':args.stage,'store':key,'tokens':receipt.memory_tokens,'seconds':row['compile_and_save_seconds']}),flush=True)
            write_json(destination,{**common,'rows':rows,'payloads':payloads()});return

        prepared_path=root/f'{phase}_prepare.json';prepared=json.loads(prepared_path.read_text())
        if prepared['pid']==os.getpid() or prepared['model_identity']!=backend.identity:
            raise ValueError('Preparation must use identical model in separate process')
        before=payloads()
        if before!=prepared['payloads']:raise ValueError('Snapshot changed before inference')
        common.update(prepare_sha256=digest(prepared_path),prepare_pid=prepared['pid'],
                      construction_seconds=construction,inspect={key:m.inspect() for key,m in memories.items()},
                      payloads_before=before)

        def resolve(case,cfg):
            mid='empty' if cfg['rendering']=='empty' else case['memory_id']
            return mid+'::'+store_key(cfg)

        def invoke(case,name,rotation=0,*,mode_override=None,capture=False,timed=False,audited=True):
            cfg=configs[name];key=resolve(case,cfg);memory=memories[key]
            order=option_order(case['options'],cfg,rotation);options=[case['options'][i] for i in order]
            backend.release_memory();backend.synchronize()
            if timed:active_before=mx.get_active_memory();mx.reset_peak_memory()
            audit={'loads':0,'prefill_lengths':[],'readouts':[],'generated_calls':0} if audited else None
            previous=(memory.readout.forward,backend.load_state,backend.prefill,backend.generate)
            if audited:
                def forward(adapter,state,tokens,labels,capture_logprobs=False):
                    audit['readouts'].append({'start_offset':backend.offset(state),'input_tokens':len(tokens),'labels':list(labels)})
                    return previous[0](adapter,state,tokens,labels,capture_logprobs)
                def load(*a,**kw):audit['loads']+=1;return previous[1](*a,**kw)
                def prefill(state,tokens):audit['prefill_lengths'].append(len(tokens));return previous[2](state,tokens)
                def generate(*a,**kw):audit['generated_calls']+=1;raise ValueError('Typed decision attempted generation')
                memory.readout.forward,backend.load_state,backend.prefill,backend.generate=forward,load,prefill,generate
            mode=mode_override or cfg['mode']
            try:
                start=time.perf_counter()
                result=(memory.decide(case['question'],options,capture_logprobs=capture) if mode=='disk' else
                        memory.decide_fresh(case['question'],options,mode=mode,capture_logprobs=capture))
                backend.synchronize();seconds=time.perf_counter()-start
            finally:
                memory.readout.forward,backend.load_state,backend.prefill,backend.generate=previous
            metrics=None if not timed else {'active_before_bytes':active_before,'active_after_bytes':mx.get_active_memory(),'peak_bytes':mx.get_peak_memory()}
            answer=asdict(result);full=answer.pop('full_logprobs',None)
            answer['full_probability_sha256']=None if full is None else hashlib.sha256(np.asarray(full,dtype='<f4').tobytes()).hexdigest()
            answer['full_probability_shape']=None if full is None else [len(full)]
            return {'answer':answer,'semantic_order':order,'seconds_api':seconds,'memory_metrics':metrics,
                    'execution_audit':audit,'store':key},full

        if args.stage.endswith('_evaluate'):
            rows=[];parity=[];parity_set=set(protocol['plans']['parity_ids']) if phase=='holdout' else set()
            plan=protocol['plans'][phase]
            for i,item in enumerate(plan):
                case=cases[item['case_id']];answers={};audits={}
                for name in item['order']:
                    cfg=configs[name];memory=memories[resolve(case,cfg)]
                    order=option_order(case['options'],cfg,item['rotation'])
                    native=memory.audit_prompt(case['question'],[case['options'][k] for k in order])
                    audits[name]={'native_prompt_tokens':len(native),'native_prompt_sha256':hashlib.sha256(json.dumps(native).encode()).hexdigest()}
                    capture=item['rotation']==0 and case['id'] in parity_set and name=='baseline'
                    answers[name],full=invoke(case,name,item['rotation'],capture=capture)
                    if item['rotation']==0 and case['id'] in parity_set and name in ('baseline','optimized'):
                        replay,_=invoke(case,name,mode_override='replay',capture=capture)
                        a,b=answers[name]['answer'],replay['answer']
                        same=all(a[k]==b[k] for k in ('label_logits','probabilities','index','answer'))
                        vocabulary_equal=a['full_probability_sha256']==b['full_probability_sha256'] if capture else None
                        if not same or vocabulary_equal is False:raise ValueError('Restored/replayed readout parity failed')
                        parity.append({'case_id':case['id'],'method':name,'replay':replay,'restricted_exact':same,'full_vocabulary_exact':vocabulary_equal})
                rows.append({**item,'answers':answers,'prompt_audits':audits})
                write_json(root/f'partial_{args.stage}.json',{**common,'rows':rows,'parity':parity})
                print(json.dumps({'stage':args.stage,'done':i+1,'total':len(plan)}),flush=True)
            after=payloads()
            if after!=before:raise ValueError('Inference mutated persisted snapshot')
            write_json(destination,{**common,'rows':rows,'parity':parity,'payloads_after':after});return

        evaluated=root/'holdout_evaluate.json'
        if not evaluated.exists():raise ValueError('Capture held-out outputs before timing')
        common['evaluate_sha256']=digest(evaluated)
        warmups=[]
        for domain in dict.fromkeys(c['domain'] for c in data['cases']):
            case=next(c for c in data['cases'] if c['domain']==domain)
            for name in protocol['plans']['timing'][0]['order']:
                result,_=invoke(case,name,timed=False,audited=False)
                warmups.append({'domain':domain,'method':name,**result})
        rows=[];plan=protocol['plans']['timing']
        for i,item in enumerate(plan):
            case=cases[item['case_id']];answers={}
            for name in item['order']:answers[name],_=invoke(case,name,timed=True,audited=False)
            rows.append({**item,'answers':answers})
            write_json(root/'partial_timing.json',{**common,'rows':rows,'warmups':warmups})
            if (i+1)%4==0:print(json.dumps({'stage':'timing','done':i+1,'total':len(plan)}),flush=True)
        after=payloads()
        if after!=before:raise ValueError('Timing mutated persisted snapshot')
        write_json(destination,{**common,'rows':rows,'warmups':warmups,'payloads_after':after})
    finally:
        for memory in memories.values():memory.close()
        if backend is not None:backend.release_memory()
        if previous_limit is not None:mx.set_wired_limit(previous_limit)


if __name__=='__main__':main()
