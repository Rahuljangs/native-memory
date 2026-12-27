"""Actual .nmem/JSON scoped revalidation over frozen, evaluator-only execution receipts."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile

from attachable_memory import MemoryFile
from attachable_memory.revalidation import ProcedureMemory, digest
from json_memory import JsonProcedureMemory
from library_lab import load_manifest, public_procedure
from policy import BUDGETS, canonical, validate, scope, choose_budget

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / 'evidence'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def load_grid(environment):
    packages, rows = {}, {}
    for library in ('numpy', 'pandas', 'pydantic'):
        receipt = json.loads((EVIDENCE/(environment+'-grid')/(library+'.json')).read_text())
        packages[library] = receipt
        for row in receipt['rows']:
            key = (row['procedure_id'], row['variant'], row['split'], row['index'])
            if key in rows:
                raise ValueError('Duplicate raw result')
            rows[key] = row
    return packages, rows


def fingerprint(package, grid):
    return {'package': package, 'version': grid['package_versions'][package], 'python': grid['python'],
            'machine': grid['machine'], 'platform': grid['platform']}


def metrics(reuse, target, probes):
    correct = target['evaluation']['correct']
    return {'reuse': reuse, 'correct_reuse': reuse and correct, 'unsafe_reuse': reuse and not correct,
            'accepted_wrong': reuse and target['observation']['accepted'] and not correct,
            'appropriate_abstention': not reuse and not correct, 'unnecessary_abstention': not reuse and correct,
            'probe_calls': probes, 'downstream_calls': int(reuse)}


def summarize(rows):
    names = ('reuse','correct_reuse','unsafe_reuse','accepted_wrong','appropriate_abstention','unnecessary_abstention','probe_calls','downstream_calls')
    return {'tasks': len(rows), **{name: sum(row[name] for row in rows) for name in names}}


def bank_for(procedure, old):
    return [old[(procedure['id'],'source',split,index)] for split in ('build','probes') for index in range(len(procedure['inputs'][split]))]


def document_for(procedure, bank):
    return {'procedure': public_procedure(procedure), 'reference_bank': [
        {'input': row['input'], 'result': row['observation']['result']} for row in bank],
        'observed_traces': sorted(set().union(*(row['observation']['callable_trace'] for row in bank))),
        'dependency_limit': 'Host-observed configured package environments; profiler trace is incomplete. No automatic dependency-discovery claim.'}


def trial(procedures, library, method, budget, old_meta, old, target_meta, target, namespace):
    """Fresh files per trial/fold; JSON and .nmem use identical paid observations."""
    rows = []
    validator = 'nearest-revalidation-v1:' + sha(HERE/'policy.py')
    with tempfile.TemporaryDirectory(prefix='nmem-revalidation-') as temporary:
        memory_path, json_path = Path(temporary)/'study.nmem', Path(temporary)/'control.json'
        with MemoryFile(memory_path) as memory:
            native, control = ProcedureMemory(memory), JsonProcedureMemory(json_path)
            for package in old_meta[library]['package_versions']:
                for store in (native, control):
                    store.set_environment(package, fingerprint(package, old_meta[library]))
            for procedure in procedures:
                bank = bank_for(procedure, old)
                for store in (native, control):
                    store.install(procedure['id'], document_for(procedure, bank), list(old_meta[library]['package_versions']))
                # Persist old compatibility, then prove the upgrade expires it.
                for query in procedure['inputs']['downstream']:
                    old_probes = [{'id':'probe-'+str(i), 'input':r['input'], 'expected':r['observation']['result'],
                                   'observation':r['observation']} for i,r in enumerate(bank)]
                    for store in (native, control):
                        ticket = store.capture(procedure['id'], input_scope=scope(query,method,budget), validator=validator)
                        assert store.record(ticket, old_probes)['reuse']
            for package in target_meta[library]['package_versions']:
                for store in (native, control):
                    store.set_environment(package, fingerprint(package,target_meta[library]))
        # Reopen both stores before target validation: inputs come from persisted .nmem.
        with MemoryFile(memory_path) as memory:
            native, control = ProcedureMemory(memory), JsonProcedureMemory(json_path)
            for procedure in procedures:
                bank_rows = bank_for(procedure, old)
                for index, query in enumerate(procedure['inputs']['downstream']):
                    ticket = native.capture(procedure['id'], input_scope=scope(query,method,budget), validator=validator)
                    json_ticket = control.capture(procedure['id'], input_scope=scope(query,method,budget), validator=validator)
                    assert native.lookup(ticket) is None and control.lookup(json_ticket) is None
                    old_bank = ticket['procedure']['document']['reference_bank']
                    paid = []
                    def observe(probe_index):
                        reference = bank_rows[probe_index]
                        row = target[(procedure['id'],'source',reference['split'],reference['index'])]
                        paid.append({'index':probe_index, 'split':reference['split'], 'split_index':reference['index'],
                                     'observation_sha256':digest(row['observation'])})
                        # No downstream result, oracle or label crosses the callback boundary.
                        return deepcopy(row['observation'])
                    selection = validate(query, old_bank, observe, method=method,budget=budget)
                    native_receipt = native.record(ticket,selection['probes'])
                    json_receipt = control.record(json_ticket,selection['probes'])
                    assert canonical(native_receipt) == canonical(json_receipt)
                    assert native_receipt['reuse'] == selection['reuse']
                    downstream = target[(procedure['id'],'source','downstream',index)]
                    rows.append({'procedure_id':procedure['id'],'library':library,'downstream_index':index,
                        'namespace':namespace,'method':method,'budget':budget,'query':query,
                        'input_scope':ticket['input_scope'],'validator':validator,
                        'procedure_sha256':ticket['procedure']['document_sha256'],
                        'environments':ticket['environments'],'ranked_indices':selection['ranked_indices'],
                        'paid_probes':paid,'receipt_sha256':digest(native_receipt),'json_receipt_sha256':digest(json_receipt),
                        'upgrade_expired_old_receipt':True,
                        **metrics(selection['reuse'],downstream,len(paid))})
        # Close/reopen again. Exact repeats require zero new probes, including
        # persisted negative receipts (which still cause abstention, not success).
        with MemoryFile(memory_path) as memory:
            native, control = ProcedureMemory(memory), JsonProcedureMemory(json_path)
            for row in rows:
                for store in (native,control):
                    ticket = store.capture(row['procedure_id'],input_scope=row['input_scope'],validator=row['validator'])
                    receipt = store.lookup(ticket)
                    assert digest(receipt) == row['receipt_sha256']
                row['reopen_receipt_hit'] = True
                row['repeat_probe_calls'] = 0
    return rows


def main():
    output = EVIDENCE/'selection.json'
    if output.exists():
        raise FileExistsError('Refusing to replace results')
    freeze = json.loads((EVIDENCE/'selection-freeze.json').read_text())
    for relative, expected in freeze['sha256'].items():
        assert sha(ROOT/relative) == expected, relative
    manifest = load_manifest()
    old_meta, old = load_grid('old')
    target_meta, target = load_grid('target')
    # All old labels only decide eligibility, never probe ranking.
    valid = [p for p in manifest['procedures'] if all(old[(p['id'],'source',s,i)]['evaluation']['correct']
             for s, values in p['inputs'].items() for i in range(len(values)))]
    assert len(valid) == 30
    write(EVIDENCE/'selection-run-protocol.json',{'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'implementation_timing':'Runner completed after fixture/selector freeze and target materialization; selector,loss,features,budgets and fixtures unchanged. This is not an independently registered study.',
        'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),HERE/'json_memory.py',HERE/'policy.py',ROOT/'src/attachable_memory/revalidation.py')},
        'inputs':{str(p.relative_to(ROOT)):sha(p) for name in ('old','target') for p in sorted((EVIDENCE/(name+'-grid')).glob('*.json'))},
        'cost_scope':'Offline replay charges requested probe observations; materialization ran the full grid once. No latency claim. JSON uses non-fsync writes; native uses SQLite sync.'})
    curves = []
    for library in manifest['environments']:
        procedures = [p for p in valid if p['library']==library]
        for method in ('nearest','random'):
            for budget in BUDGETS:
                curves.extend(trial(procedures,library,method,budget,old_meta,old,target_meta,target,
                                    'curve/'+library+'/'+method+'/'+str(budget)))
    folds, primary = [], []
    for library in manifest['environments']:
        tuning, chosen = {}, {}
        for method in ('nearest','random'):
            training = [r for r in curves if r['library']!=library and r['method']==method]
            assert len(training)==40*len(BUDGETS)
            chosen[method], scores = choose_budget(training)
            tuning[method] = {'training_libraries':sorted(set(r['library'] for r in training)),
                              'training_tasks_per_budget':40,'loss_by_budget':scores,'chosen_budget':chosen[method]}
        folds.append({'held_out_library':library,'tuning':tuning})
        procedures = [p for p in valid if p['library']==library]
        for policy,method,budget in [('full','all',6),('selective','nearest',chosen['nearest']),
            ('random_matched','random',chosen['nearest']),('random_tuned','random',chosen['random'])]:
            result = trial(procedures,library,method,budget,old_meta,old,target_meta,target,'fold/'+library+'/'+policy)
            primary += [{**row,'policy':policy} for row in result]
        for procedure in procedures:
            for index,query in enumerate(procedure['inputs']['downstream']):
                result = target[(procedure['id'],'source','downstream',index)]
                for policy,reuse in [('raw',True),('retire',False)]:
                    primary.append({'procedure_id':procedure['id'],'library':library,'downstream_index':index,
                        'policy':policy,'query':query,**metrics(reuse,result,0)})
    result = {'schema':'nmem-selective-revalidation-results-v1','frozen_protocol_sha256':sha(EVIDENCE/'selection-freeze.json'),
        'independent_procedures':30,'library_clusters':3,'downstream_tasks':60,'old_source_validity_checks':240,
        'old_reference_construction_calls':180,'old_introspection_calls':30,'target_signature_introspection_calls':0,
        'folds':folds,'primary':primary,'curves':curves,
        'summary':{p:summarize([r for r in primary if r['policy']==p]) for p in ('raw','retire','full','selective','random_matched','random_tuned')},
        'curves_summary':{method:{str(b):summarize([r for r in curves if r['method']==method and r['budget']==b]) for b in BUDGETS} for method in ('nearest','random')},
        'authored_repair_upper_bound':summarize([metrics(True,target[(p['id'],'repair_source','downstream',i)],0) for p in valid for i in range(2)]),
        'scope':'Directed CPU replay; no LLM choosing probes or generating repairs. Exact-query repeat hits, not universal reusable proof.'}
    write(output,result)
    print(json.dumps({'summary':result['summary'],'folds':folds,'curve_rows':len(curves),'primary_rows':len(primary)}))


if __name__=='__main__':
    main()
