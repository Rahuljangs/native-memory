"""Post-result cross-query deterministic probe observation caching control."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
DIRECTORY=HERE/'evidence/probe-cache'
sys.path.insert(0,str(ROOT/'src'))
from attachable_memory import MemoryFile
from attachable_memory.revalidation import ProcedureMemory
from json_memory import JsonProcedureMemory
from library_lab import load_manifest
from policy import order
from run_selection import load_grid, bank_for, document_for, fingerprint, metrics, summarize

STRATEGIES={'nearest_1':('nearest',1),'random_4':('random',4),'full_nearest':('nearest',6),'full_fixed':('all',6)}


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    with Path(path).open('x') as stream:
        json.dump(value,stream,indent=2,sort_keys=True)
        stream.write('\n')


def queries():
    return {name:[{key:deepcopy(row[key]) for key in ('procedure_id','library','downstream_index','query','raw_index') if key in row}
                  for row in json.loads(path.read_text())[field] if row['policy']=='selective']
            for name,path,field in (('main',HERE/'evidence/selection.json','primary'),
                                   ('stress',HERE/'evidence/stress/results.json','rows'))}


def cache_key(ticket,value):
    binding={'schema':'exact-deterministic-probe-observation-v1','procedure_id':ticket['procedure_id'],
             'document_sha256':ticket['procedure']['document_sha256'],'environments':ticket['environments'],
             'probe_input':value}
    return 'probe-observation:'+digest(binding)


class Pair:
    """Actual .nmem artifacts and persisted JSON with identical explicit dependencies."""
    def __init__(self,directory):
        self.directory=Path(directory)
        self.directory.mkdir(parents=True,exist_ok=True)
        self.memory=MemoryFile(self.directory/'memory.nmem')
        self.native=ProcedureMemory(self.memory)
        self.json=JsonProcedureMemory(self.directory/'control.json')

    def close(self):
        self.memory.close()

    def environment(self,package,value):
        self.native.set_environment(package,value)
        self.json.set_environment(package,value)

    def install(self,identifier,document,packages):
        self.native.install(identifier,document,packages)
        self.json.install(identifier,document,packages)

    def capture(self,identifier,input_scope,validator):
        return (self.native.capture(identifier,input_scope=input_scope,validator=validator),
                self.json.capture(identifier,input_scope=input_scope,validator=validator))

    def get(self,tickets,value):
        native,json_ticket=tickets
        key=cache_key(native,value)
        found=self.memory.get_view_artifact(key,native['dependencies'])
        payload=None if found is None else json.loads(found['payload'])
        stored=self.json.state.get('probe_observations',{}).get(key)
        control=None if stored is None or stored['versions']!=json_ticket['versions'] else stored['payload']
        assert canonical(payload)==canonical(control)
        if payload is not None:
            assert payload['input']==value and payload['key']==key
        return key,payload

    def put(self,tickets,value,observation):
        native,json_ticket=tickets
        key=cache_key(native,value)
        payload={'schema':'cached-probe-observation-v1','key':key,'input':deepcopy(value),'observation':deepcopy(observation)}
        assert self.memory.put_view_artifact(key,canonical(payload).encode(),{'kind':'deterministic-probe-observation'},
            native['dependencies'],max_entries=4096,max_bytes=64*1024**2)
        assert self.json._current(json_ticket)
        self.json.state.setdefault('probe_observations',{})[key]={'versions':deepcopy(json_ticket['versions']),'payload':deepcopy(payload)}
        self.json._save()
        return payload

    def record(self,tickets,probes):
        native=self.native.record(tickets[0],probes)
        control=self.json.record(tickets[1],probes)
        assert canonical(native)==canonical(control)
        return native

    def lookup(self,tickets):
        native=self.native.lookup(tickets[0])
        control=self.json.lookup(tickets[1])
        assert canonical(native)==canonical(control)
        return native


def lifecycle(directory,rows,cache_entries,documents,packages,validator):
    """Reopen and mutate independent persisted copies; no probe execution."""
    checks=[]
    for scenario in ('reopen','irrelevant_environment','changed_environment','restored_environment','changed_source','changed_probe_input'):
        copy_path=directory.parent/(directory.name+'-'+scenario)
        shutil.copytree(directory,copy_path)
        pair=Pair(copy_path)
        identifier=rows[0]['procedure_id']
        changed_package=sorted(packages)[0]
        if scenario=='irrelevant_environment':
            pair.environment('unrelated-probe-control',{'version':'1'})
        elif scenario in ('changed_environment','restored_environment'):
            pair.environment(changed_package,{**packages[changed_package],'control_edit':'changed'})
            if scenario=='restored_environment':
                pair.environment(changed_package,packages[changed_package])
        elif scenario=='changed_source':
            pair.install(identifier,{**documents[identifier],'control_edit':'changed'},list(packages))
        query_hits=probe_hits=expected_query_hits=expected_probe_hits=0
        for row in rows:
            tickets=pair.capture(row['procedure_id'],row['input_scope'],validator)
            found=pair.lookup(tickets)
            expected=scenario not in ('changed_environment','restored_environment') and not (scenario=='changed_source' and row['procedure_id']==identifier)
            assert (found is not None)==expected
            assert found is None or digest(found)==row['native_receipt_sha256']
            query_hits+=found is not None
            expected_query_hits+=expected
        for entry in cache_entries.values():
            tickets=pair.capture(entry['procedure_id'],{'schema':'probe-cache-lifecycle-v1'},validator)
            value=entry['input'] if scenario!='changed_probe_input' else {'different_probe_input':entry['input']}
            _,found=pair.get(tickets,value)
            expected=scenario not in ('changed_environment','restored_environment','changed_probe_input') and not (scenario=='changed_source' and entry['procedure_id']==identifier)
            assert (found is not None)==expected
            assert found is None or digest(found)==entry['payload_sha256']
            probe_hits+=found is not None
            expected_probe_hits+=expected
        pair.close()
        checks.append({'scenario':scenario,'query_checks':len(rows),'query_hits':query_hits,'expected_query_hits':expected_query_hits,
                       'probe_checks':len(cache_entries),'probe_hits':probe_hits,'expected_probe_hits':expected_probe_hits,'passed':True})
    return checks


def run_library(corpus,strategy,query_rows,procedures,old,target,target_meta,downstream,directory,validator):
    method,budget=STRATEGIES[strategy]
    pair=Pair(directory)
    library=query_rows[0]['library']
    packages={name:fingerprint(name,target_meta[library]) for name in target_meta[library]['package_versions']}
    for name,value in packages.items():
        pair.environment(name,value)
    documents={identifier:document_for(procedures[identifier],bank_for(procedures[identifier],old)) for identifier in dict.fromkeys(q['procedure_id'] for q in query_rows)}
    for identifier,document in documents.items():
        pair.install(identifier,document,list(packages))
    rows=[]
    cache_entries={}
    for query_row in query_rows:
        identifier=query_row['procedure_id']
        bank=bank_for(procedures[identifier],old)
        ranking=order(query_row['query'],[r['input'] for r in bank],method)
        input_scope={'schema':'probe-cache-control-query-v1','query_sha256':digest(query_row['query']),'strategy':strategy}
        tickets=pair.capture(identifier,input_scope,validator)
        cache_reads=[]
        used=[]
        selected={}
        new_calls=0
        def lookup(index):
            key,payload=pair.get(tickets,bank[index]['input'])
            cache_reads.append({'bank_index':index,'key':key,'hit':payload is not None,
                                'payload_sha256':None if payload is None else digest(payload)})
            return key,payload
        # Full logical conjunction may reject from any already known failed
        # bank observation. All six cache reads are accounted, even unused hits.
        short_circuit=None
        if budget==6:
            selected={index:lookup(index) for index in ranking}
            short_circuit=next((index for index in ranking if selected[index][1] is not None and
                (not selected[index][1]['observation']['accepted'] or canonical(selected[index][1]['observation']['result'])!=canonical(bank[index]['observation']['result']))),None)
        execution=[short_circuit] if short_circuit is not None else ranking[:budget]
        probes=[]
        for index in execution:
            key,payload=selected[index] if budget==6 else lookup(index)
            from_cache=payload is not None
            if payload is None:
                reference=bank[index]
                observation=deepcopy(target[(identifier,'source',reference['split'],reference['index'])]['observation'])
                new_calls+=1
                payload=pair.put(tickets,reference['input'],observation)
                cache_entries[key]={'procedure_id':identifier,'bank_index':index,'input':reference['input'],
                                    'payload_sha256':digest(payload),'observation_sha256':digest(observation)}
            observation=payload['observation']
            matches=observation['accepted'] and canonical(observation['result'])==canonical(bank[index]['observation']['result'])
            used.append({'bank_index':index,'key':key,'from_cache':from_cache,'observation_sha256':digest(observation),'matches_old':matches})
            probes.append({'id':'probe-'+str(index),'input':bank[index]['input'],'expected':bank[index]['observation']['result'],
                           'observation':observation})
            if not matches:
                break
        receipt=pair.record(tickets,probes)
        target_row=downstream[(identifier,query_row['downstream_index'])]
        decision=all(r['matches_old'] for r in used)
        assert receipt['reuse']==decision
        rows.append({**query_row,'corpus':corpus,'strategy':strategy,'ranking':ranking,'budget':budget,
            'input_scope':input_scope,'validator':validator,'document_sha256':tickets[0]['procedure']['document_sha256'],
            'environments':tickets[0]['environments'],'dependency_sha256':digest(tickets[0]['dependencies']),
            'cache_reads':cache_reads,'used_probes':used,'failed_cache_short_circuit':short_circuit,
            'new_probe_calls':new_calls,'cache_lookup_calls':len(cache_reads),'cache_hits':sum(r['hit'] for r in cache_reads),
            'consumed_cache_hits':sum(r['from_cache'] for r in used),
            'native_receipt_sha256':digest(receipt),'json_receipt_sha256':digest(receipt),
            **metrics(decision,target_row,len(used))})
    pair.close()
    checks=lifecycle(directory,rows,cache_entries,documents,packages,validator)
    return rows,cache_entries,checks


def source_and_inputs():
    sources=[Path(__file__),HERE/'PROBE_CACHE_PROTOCOL.md',HERE/'policy.py',HERE/'json_memory.py',HERE/'run_selection.py',
             HERE/'library_lab.py',ROOT/'src/attachable_memory/__init__.py',
             ROOT/'src/attachable_memory/revalidation.py',ROOT/'src/attachable_memory/store.py']
    inputs=[HERE/'library_manifest.json',HERE/'evidence/selection.json',HERE/'evidence/stress/results.json']
    inputs += [p for environment in ('old','target') for p in sorted((HERE/'evidence'/(environment+'-grid')).glob('*.json'))]
    inputs += sorted((HERE/'evidence/stress').glob('target-*.json'))
    return {str(p.relative_to(ROOT)):sha(p) for p in sources},{str(p.relative_to(ROOT)):sha(p) for p in inputs}


def freeze():
    DIRECTORY.mkdir(parents=True,exist_ok=True)
    source_hashes,input_hashes=source_and_inputs()
    write(DIRECTORY/'freeze.json',{'schema':'post-result-cross-query-probe-cache-v1','frozen_at_utc':datetime.now(timezone.utc).isoformat(),
        'post_result':True,'before_first_control_evaluation':True,'source_sha256':source_hashes,'inputs_sha256':input_hashes,
        'query_order_sha256':{name:digest(rows) for name,rows in queries().items()},'strategies':STRATEGIES})


def run():
    frozen=json.loads((DIRECTORY/'freeze.json').read_text())
    source_hashes,input_hashes=source_and_inputs()
    assert source_hashes==frozen['source_sha256'] and input_hashes==frozen['inputs_sha256']
    ordered=queries()
    assert {name:digest(rows) for name,rows in ordered.items()}==frozen['query_order_sha256']
    write(DIRECTORY/'run-protocol.json',{'created_at_utc':datetime.now(timezone.utc).isoformat(),'freeze_sha256':sha(DIRECTORY/'freeze.json'),
         'classification':'Post-result deterministic probe cache control; raw observations replayed only on requested misses; no new library/model execution.'})
    _,old=load_grid('old')
    target_meta,target=load_grid('target')
    procedures={p['id']:p for p in load_manifest()['procedures']}
    validator='deterministic-probe-cache-control:'+sha(__file__)
    result={'schema':'cross-query-probe-cache-results-v1','freeze_sha256':sha(DIRECTORY/'freeze.json'),'datasets':{},
            'new_library_executions':0,'model_calls':0,'cost_scope':'Count requested uncached deterministic target-probe observations; precomputed raw-grid execution and cache I/O separately disclosed.'}
    with tempfile.TemporaryDirectory(prefix='probe-cache-control-') as temporary:
        for corpus,query_rows in ordered.items():
            original_path=HERE/'evidence/selection.json' if corpus=='main' else HERE/'evidence/stress/results.json'
            original_result=json.loads(original_path.read_text())
            original_rows=original_result['primary' if corpus=='main' else 'rows']
            originals={(r['procedure_id'],r['downstream_index'],r['policy']):r for r in original_rows}
            downstream={}
            if corpus=='main':
                downstream={(r['procedure_id'],r['downstream_index']):target[(r['procedure_id'],'source','downstream',r['downstream_index'])] for r in query_rows}
            else:
                stress={}
                for library in ('numpy','pandas','pydantic'):
                    for row in json.loads((HERE/'evidence/stress'/('target-'+library+'.json')).read_text())['rows']:
                        stress[(row['procedure_id'],row['index'])]=row
                downstream={(r['procedure_id'],r['downstream_index']):stress[(r['procedure_id'],r['raw_index'])] for r in query_rows}
            result['datasets'][corpus]={'query_order_sha256':digest(query_rows),'strategies':{}}
            for strategy in STRATEGIES:
                all_rows=[]
                entries={}
                lifecycle_checks=[]
                for library in ('numpy','pandas','pydantic'):
                    subset=[r for r in query_rows if r['library']==library]
                    directory=Path(temporary)/(corpus+'-'+strategy+'-'+library)
                    rows,cached,checks=run_library(corpus,strategy,subset,procedures,old,target,target_meta,downstream,directory,validator)
                    all_rows.extend(rows)
                    entries.update(cached)
                    lifecycle_checks.extend({'library':library,**check} for check in checks)
                original_policy={'nearest_1':'selective','random_4':'random_tuned','full_nearest':'full','full_fixed':'full'}[strategy]
                for row in all_rows:
                    prior=originals[(row['procedure_id'],row['downstream_index'],original_policy)]
                    row['matches_original_decision']=row['reuse']==prior['reuse']
                    assert row['matches_original_decision']
                    row['original_uncached_probe_calls']=prior['probe_calls']
                    # Post-decision evaluator accounting only, never visible to
                    # a cache lookup or selector: uncached same-order work.
                    bank=bank_for(procedures[row['procedure_id']],old)
                    count=0
                    for index in row['ranking'][:row['budget']]:
                        reference=bank[index]
                        observation=target[(row['procedure_id'],'source',reference['split'],reference['index'])]['observation']
                        count+=1
                        if not observation['accepted'] or canonical(observation['result'])!=canonical(reference['observation']['result']):
                            break
                    row['uncached_same_order_probe_calls']=count
                summary={**summarize(all_rows),**{key:sum(r[key] for r in all_rows) for key in ('new_probe_calls','cache_lookup_calls','cache_hits','consumed_cache_hits')},
                         **{key:sum(r[key] for r in all_rows) for key in ('original_uncached_probe_calls','uncached_same_order_probe_calls')},
                         'unique_cached_observations':len(entries)}
                assert summary['new_probe_calls']==len(entries)
                result['datasets'][corpus]['strategies'][strategy]={'rows':all_rows,'summary':summary,'cache_entries':entries,'lifecycle':lifecycle_checks}
    assert source_and_inputs()==(frozen['source_sha256'],frozen['inputs_sha256'])
    write(DIRECTORY/'results.json',result)
    print(json.dumps({name:{strategy:data['summary'] for strategy,data in value['strategies'].items()} for name,value in result['datasets'].items()},indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('freeze','run'))
    args=parser.parse_args()
    freeze() if args.action=='freeze' else run()
