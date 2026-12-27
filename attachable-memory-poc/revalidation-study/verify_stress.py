#!/usr/bin/env python3
"""Independent offline stress audit; imports neither runner, selector nor libraries."""
import argparse
from copy import deepcopy
from datetime import datetime
import json
import math
from pathlib import Path
import re

from verify_selection import (Audit, LIBRARIES, canonical, digest, file_hash, keyed,
    oracle_function, expected_row, score, summarize, resolve_source, verify as verify_main)

POLICIES = ('raw','retire','full','selective','random_tuned')
TRANSFORMS = ('increment','decrement','halve','zero')


def transformed(value, transform):
    """Independent implementation of the written four-transformation protocol."""
    if isinstance(value, dict):
        return {key:transformed(item,transform) for key,item in value.items()}
    if isinstance(value, list):
        return [transformed(item,transform) for item in value]
    numeric_string = isinstance(value,str) and re.fullmatch(r'-?\d+',value) is not None
    if type(value) not in (int,float) and not numeric_string:
        return deepcopy(value)
    number = int(value) if numeric_string else value
    if transform == 'increment':
        result = number + 1
    elif transform == 'decrement':
        result = number - 1
    elif transform == 'halve':
        result = divmod(number,2)[0] if type(number) is int else number/2
    elif transform == 'zero':
        result = 0.0 if type(number) is float else 0
    else:
        raise ValueError('Unknown stress transformation')
    return str(result) if numeric_string else result


def normalize(value):
    if type(value) is float and not math.isfinite(value):
        return {'nonfinite_float':repr(value)}
    if isinstance(value,(tuple,list)):
        return [normalize(item) for item in value]
    if isinstance(value,dict):
        return {key:normalize(item) for key,item in value.items()}
    return value


def regenerated(original):
    attempts, candidates = [], {}
    for procedure in original['procedures']:
        seen = {canonical(value) for values in procedure['inputs'].values() for value in values}
        unique = []
        for base_index, value in enumerate(procedure['inputs']['downstream']):
            for transform in TRANSFORMS:
                candidate = transformed(value,transform)
                new = canonical(candidate) not in seen
                attempts.append({'procedure_id':procedure['id'],'base_index':base_index,'transform':transform,
                    'candidate':candidate,'unique_new_input':new,'challenge_index':len(unique) if new else None})
                if new:
                    unique.append(candidate)
                    seen.add(canonical(candidate))
        candidates[procedure['id']] = unique
    return attempts,candidates


def verify(root, check_current_sources=False):
    root = Path(root)
    directory = root/'evidence/stress'
    required = [directory/name for name in ('freeze.json','run-protocol.json','manifest.json','attempts.json','results.json')]
    required += [directory/(environment+'-'+library+'.json') for environment in ('old','target') for library in LIBRARIES]
    missing = [str(path.relative_to(root)) for path in required if not path.is_file()]
    if missing:
        return {'status':'incomplete','passed':False,'checks':0,'errors':[],'missing':missing}
    audit = Audit()
    try:
        details = _verify(root,audit,check_current_sources)
    except (ValueError,TypeError,KeyError,IndexError,OSError,AssertionError) as error:
        audit.check(False,'Malformed stress evidence: '+str(error))
        details = {}
    return {'status':'failed' if audit.errors else 'complete','passed':not audit.errors,
            'checks':audit.checks,'errors':audit.errors,**details}


def _verify(root,audit,check_sources):
    directory = root/'evidence/stress'
    original = json.loads((root/'library_manifest.json').read_text())
    manifest = json.loads((directory/'manifest.json').read_text())
    actual = json.loads((directory/'results.json').read_text())
    freeze = json.loads((directory/'freeze.json').read_text())
    protocol = json.loads((directory/'run-protocol.json').read_text())
    selection = json.loads((root/'evidence/selection.json').read_text())
    main_check = verify_main(root,check_sources)
    audit.check(main_check['passed'],'Independent primary-study verification failed: '+repr(main_check['errors']))
    audit.equal(actual['schema'],'nmem-supplementary-input-stress-v1','Stress schema differs')
    audit.equal(actual['freeze_sha256'],file_hash(directory/'freeze.json'),'Result freeze hash differs')
    audit.equal(protocol['freeze_sha256'],file_hash(directory/'freeze.json'),'Run freeze hash differs')
    audit.check(datetime.fromisoformat(freeze['frozen_at_utc']) < datetime.fromisoformat(protocol['created_at_utc']),
                'Stress protocol was not frozen before execution')
    audit.equal(freeze['source_sha256']['revalidation-study/evidence/selection.json'],
                file_hash(root/'evidence/selection.json'),'Primary decisions changed after stress freeze')
    for name in ('manifest.json','attempts.json'):
        audit.equal(freeze['source_sha256']['revalidation-study/evidence/stress/'+name],file_hash(directory/name),
                    'Frozen stress input hash differs: '+name)
    audit.equal(freeze['policy_retraining'],False,'Stress was configured to retune policy')
    audit.equal(freeze['post_main_result'],True,'Stress post-main classification missing')
    resolutions=[]
    if check_sources:
        for name,checksum in {**freeze['source_sha256'],**protocol['source_sha256']}.items():
            resolutions.append(resolve_source(root,name,checksum))
    attempts,candidates = regenerated(original)
    audit.equal(json.loads((directory/'attempts.json').read_text()),attempts,'Transformation/deduplication ledger differs')
    audit.equal(len(attempts),240,'Expected four transforms of two inputs for thirty procedures')
    audit.equal(freeze['attempts'],len(attempts),'Frozen attempt count differs')
    audit.equal(freeze['unique_candidates'],sum(map(len,candidates.values())),'Frozen unique candidate count differs')
    expected_procedures=deepcopy(original['procedures'])
    for procedure in expected_procedures:
        procedure['inputs']['downstream']=candidates[procedure['id']]
    audit.equal(manifest['procedures'],expected_procedures,'Stress changed sources, probes, repairs or candidate inputs')
    audit.equal({k:v for k,v in manifest.items() if k not in ('procedures','classification')},
                {k:v for k,v in original.items() if k not in ('procedures','classification')},'Stress changed environment/source metadata')
    procedures={p['id']:p for p in expected_procedures}
    oracles={p['id']:oracle_function(p['oracle_source']) for p in expected_procedures}
    oracle_results={}
    for identifier,values in candidates.items():
        for index,value in enumerate(values):
            try:
                result,error=normalize(oracles[identifier](deepcopy(value))),None
            except Exception as exception:
                result,error=None,{'type':type(exception).__name__,'message':str(exception)}
            oracle_results[(identifier,index)]=(result,error)
    grids={}
    for environment in ('old','target'):
        grids[environment]={}
        for library in LIBRARIES:
            package=json.loads((directory/(environment+'-'+library+'.json')).read_text())
            audit.equal(package['manifest_sha256'],file_hash(directory/'manifest.json'),'Stress worker manifest differs')
            specification=manifest['environments'][library][environment]
            audit.equal(package['package_versions'],specification['packages'],'Stress package versions differ')
            audit.equal(package['python'],specification['python'],'Stress Python differs')
            audit.equal(package['network_attempts'],[],'Stress worker attempted network')
            audit.equal(package['model_calls'],0,'Stress worker called a model')
            audit.equal(package['mlx_imported'],False,'Stress worker imported MLX')
            audit.equal(package['worker_stderr'],'','Stress worker emitted stderr')
            raw=keyed(package['rows'],('procedure_id','index'))
            expected={(p['id'],i) for p in expected_procedures if p['library']==library for i in range(len(candidates[p['id']]))}
            audit.check(set(raw)==expected,'Stress raw coverage differs: '+environment+'/'+library)
            for key,row in raw.items():
                audit.equal(row['input'],candidates[key[0]][key[1]],'Stress raw input index differs: '+repr(key))
                audit.equal(row['variant'],'source','Stress executed an unauthorized repair')
                audit.equal(row['split'],'downstream','Stress row is not a challenge candidate')
                audit.equal(row['library'],library,'Stress library field differs')
                audit.equal(row['environment'],environment,'Stress environment field differs')
                observation=row['observation']
                audit.check(type(observation['accepted']) is bool,'Stress acceptance is not boolean')
                audit.check('result' in observation,'Stress observation omits explicit result')
                audit.equal(observation['accepted'],observation['error'] is None,'Stress acceptance/error mismatch')
                audit.check(not {'oracle','correct','expected','private','evaluation','change_class'}.intersection(observation),
                            'Evaluator information in stress observation')
                audit.equal(observation['package_versions'],specification['packages'],'Observed package versions differ')
                audit.equal('signatures' in observation,environment=='old','Unpaid target signature metadata')
                oracle,error=oracle_results[key]
                audit.equal(row['evaluation']['oracle'],oracle,'Stress oracle output differs: '+repr(key))
                audit.equal(row['evaluation']['oracle_error'],error,'Stress oracle error differs: '+repr(key))
                correct=observation['accepted'] and error is None and canonical(observation['result'])==canonical(oracle)
                audit.equal(row['evaluation']['correct'],correct,'Stress scoring differs: '+repr(key))
                row['_verified_correct']=correct
                grids[environment][key]=row
    eligibility=[]
    revised=[]
    raw_index_for={}
    for source in original['procedures']:
        procedure=deepcopy(source)
        procedure['inputs']['downstream']=[]
        for raw_index,query in enumerate(candidates[source['id']]):
            prior=grids['old'][(source['id'],raw_index)]
            allowed=prior['_verified_correct']
            eligibility.append({'procedure_id':source['id'],'library':source['library'],'raw_index':raw_index,
                'eligible':allowed,'old_accepted':prior['observation']['accepted'],'old_oracle_error':prior['evaluation']['oracle_error']})
            if allowed:
                local_index=len(procedure['inputs']['downstream'])
                procedure['inputs']['downstream'].append(query)
                raw_index_for[(source['id'],local_index)]=raw_index
        if procedure['inputs']['downstream']:
            revised.append(procedure)
    audit.equal(actual['eligibility'],eligibility,'Old-only eligibility ledger differs')
    old,target,metadata={},{},{}
    for environment in ('old','target'):
        for library in LIBRARIES:
            package=json.loads((root/'evidence'/(environment+'-grid')/(library+'.json')).read_text())
            if environment=='target':
                metadata[library]=package
            for row in package['rows']:
                (old if environment=='old' else target)[(row['procedure_id'],row['variant'],row['split'],row['index'])]=row
    # Only downstream evaluator rows are replaced. Original six reference and
    # target probe observations remain exactly the main-study raw receipts.
    for (identifier,local_index),raw_index in raw_index_for.items():
        target[(identifier,'source','downstream',local_index)]=grids['target'][(identifier,raw_index)]
    folds={fold['held_out_library']:fold for fold in selection['folds']}
    policy_hash=freeze['source_sha256']['revalidation-study/policy.py']
    validator='nearest-revalidation-v1:'+policy_hash
    expected_rows=[]
    for procedure in revised:
        library=procedure['library']
        chosen={method:folds[library]['tuning'][method]['chosen_budget'] for method in ('nearest','random')}
        audit.equal(len(procedure['inputs']['build'])+len(procedure['inputs']['probes']),6,'Reference bank changed size')
        for index,query in enumerate(procedure['inputs']['downstream']):
            raw_index=raw_index_for[(procedure['id'],index)]
            for policy,method,budget in (('full','all',6),('selective','nearest',chosen['nearest']),('random_tuned','random',chosen['random'])):
                expected=expected_row(procedure,index,method,budget,'stress/'+library+'/'+policy,old,target,metadata,validator)
                expected_rows.append({**expected,'policy':policy,'raw_index':raw_index})
            for policy,reuse in (('raw',True),('retire',False)):
                expected_rows.append({'procedure_id':procedure['id'],'library':library,'downstream_index':index,
                    'raw_index':raw_index,'query':query,'policy':policy,
                    **score(reuse,target[(procedure['id'],'source','downstream',index)],0)})
    expected=keyed(expected_rows,('procedure_id','downstream_index','policy'))
    recorded=keyed(actual['rows'],('procedure_id','downstream_index','policy'))
    audit.check(set(recorded)==set(expected),'Stress policy/task coverage differs')
    for key,row in expected.items():
        audit.equal(recorded.get(key),row,'Stress mapping/ranking/probe/receipt/metric differs: '+repr(key))
    summary={policy:summarize([r for r in expected_rows if r['policy']==policy]) for policy in POLICIES}
    audit.equal(actual['summary'],summary,'Stress aggregate differs')
    for key,value in {'attempted_transformations':len(attempts),'unique_candidates':len(eligibility),
                      'eligible_candidates':len(raw_index_for),'eligible_procedures':len(revised)}.items():
        audit.equal(actual[key],value,'Stress denominator differs: '+key)
    counterexamples=[{k:row[k] for k in ('procedure_id','downstream_index','raw_index','query','policy','paid_probes')}
                     for row in expected_rows if row['policy']=='selective' and row['unsafe_reuse']]
    coverage={library:{'unique':sum(r['library']==library for r in eligibility),
                       'eligible':sum(r['library']==library and r['eligible'] for r in eligibility),
                       'eligible_procedures':sum(p['library']==library for p in revised)} for library in LIBRARIES}
    return {'results_sha256':file_hash(directory/'results.json'),'main_verifier_checks':main_check['checks'],
            'source_resolution':resolutions,'attempts_verified':len(attempts),'raw_operations_verified':sum(len(g) for g in grids.values()),
            'rows_verified':len(expected_rows),'coverage':coverage,'summary':summary,'selective_counterexamples':counterexamples,
            'limits':['Post-main deterministic perturbations of known families; not independent confirmation or additional families.',
                      'Offline recomputation uses only stdlib oracles, not new library/model execution.',
                      'Lifecycle booleans are preserved runner assertions; deleted SQLite histories are not replayed.',
                      'All unique candidates were materialized under both releases; paid validation counts are replay costs, not total execution cost.']}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--check-current-sources',action='store_true')
    parser.add_argument('--output',type=Path)
    arguments=parser.parse_args()
    result=verify(arguments.root,arguments.check_current_sources)
    if arguments.output and result['status']!='incomplete':
        with arguments.output.open('x') as stream:
            json.dump(result,stream,indent=2,sort_keys=True)
            stream.write('\n')
    print(json.dumps({key:result[key] for key in ('status','passed','checks','errors')},indent=2))
    raise SystemExit(0 if result['passed'] else 2)
