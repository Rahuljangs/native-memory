"""Actual SEPM/LangGraph storage parity for already selected validation receipts.

This is a mechanical lifecycle control, not a new selection-quality experiment.
The worker receives receipts and public current binding tokens, never task gold.
"""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
from time import perf_counter
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TRANSFER = ROOT / 'transfer-study'
PIN = 'c26a545cf135d219a97340fbb7a139e0dba70a2e'
SCENARIOS = ('exact_reopen', 'irrelevant_environment_write', 'changed_input_scope',
             'changed_validator', 'changed_environment', 'environment_restored',
             'environment_deleted', 'environment_delete_reinsert', 'procedure_edited')


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def conditions(procedure_id, dependencies, input_scope, validator):
    return ['procedure:' + digest(procedure_id), 'bindings:' + digest(dependencies),
            'scope:' + digest(input_scope), 'validator:' + digest(validator)]


def prepare(selection):
    sys.path.insert(0, str(ROOT / 'src'))
    from attachable_memory import MemoryFile
    from attachable_memory.revalidation import ProcedureMemory, SCOPE
    from library_lab import load_manifest
    from run_selection import load_grid, bank_for, document_for
    procedures = {p['id']:p for p in load_manifest()['procedures']}
    _, old = load_grid('old')
    _, target = load_grid('target')
    records, checks = [], []
    selected = [r for r in selection['primary'] if r['policy'] == 'selective']
    assert len(selected) == 60
    with tempfile.TemporaryDirectory(prefix='nmem-existing-controls-') as temporary:
        for ordinal, row in enumerate(selected):
            procedure = procedures[row['procedure_id']]
            bank = bank_for(procedure, old)
            document = document_for(procedure, bank)
            assert digest(document) == row['procedure_sha256']
            probes = []
            for paid in row['paid_probes']:
                reference = bank[paid['index']]
                observed = target[(procedure['id'], 'source', paid['split'], paid['split_index'])]['observation']
                assert digest(observed) == paid['observation_sha256']
                probes.append({'id':'probe-' + str(paid['index']), 'input':reference['input'],
                               'expected':reference['observation']['result'], 'observation':observed})
            base = Path(temporary) / ('base-' + str(ordinal) + '.nmem')
            with MemoryFile(base) as memory:
                host = ProcedureMemory(memory)
                for package, fingerprint in row['environments'].items():
                    host.set_environment(package, fingerprint)
                host.install(procedure['id'], document, sorted(row['environments']))
                ticket = host.capture(procedure['id'], input_scope=row['input_scope'], validator=row['validator'])
                receipt = host.record(ticket, probes)
                assert digest(receipt) == row['receipt_sha256'] == row['json_receipt_sha256']
                assert receipt['reuse'] == row['reuse']
                bound = conditions(procedure['id'], ticket['dependencies'], row['input_scope'], row['validator'])
            record_id = digest([procedure['id'], row['input_scope'], row['validator']])
            scenarios = []
            for scenario in SCENARIOS:
                clone = Path(temporary) / ('copy-' + str(ordinal) + '-' + scenario + '.nmem')
                shutil.copyfile(base, clone)  # Closed DELETE-journal database.
                with MemoryFile(clone) as memory:
                    host = ProcedureMemory(memory)
                    requested_scope, validator = deepcopy(row['input_scope']), row['validator']
                    package = sorted(row['environments'])[0]
                    original_environment = row['environments'][package]
                    changed_environment = {**original_environment, 'control_revision':'changed'}
                    if scenario == 'irrelevant_environment_write':
                        host.set_environment('unrelated-control-package', {'version':'1'})
                    elif scenario == 'changed_input_scope':
                        requested_scope['input_sha256'] = digest(['different-query', requested_scope['input_sha256']])
                    elif scenario == 'changed_validator':
                        validator += ':different-control-validator'
                    elif scenario in {'changed_environment', 'environment_restored'}:
                        host.set_environment(package, changed_environment)
                        if scenario == 'environment_restored':
                            host.set_environment(package, original_environment)
                    elif scenario in {'environment_deleted', 'environment_delete_reinsert'}:
                        memory.delete('environment:' + package, scope=SCOPE)
                        if scenario == 'environment_delete_reinsert':
                            host.set_environment(package, original_environment)
                    elif scenario == 'procedure_edited':
                        host.install(procedure['id'], {**document, 'control_edit':'changed'}, sorted(row['environments']))
                    try:
                        current = host.capture(procedure['id'], input_scope=requested_scope, validator=validator)
                        found = host.lookup(current)
                        dependencies = current['dependencies']
                    except ValueError:
                        if scenario != 'environment_deleted':
                            raise
                        found = None
                        _, dependencies = memory.view_snapshot(scope=SCOPE, keys=ticket['dependencies']['keys'])
                    context = conditions(procedure['id'], dependencies, requested_scope, validator)
                    expected_hit = scenario in {'exact_reopen', 'irrelevant_environment_write'}
                    assert (found is not None) == expected_hit
                    assert found is None or digest(found) == row['receipt_sha256']
                    check_id = record_id + ':' + scenario
                    scenarios.append({'id':check_id, 'scenario':scenario, 'context_facts':context})
                    checks.append({'id':check_id, 'record_id':record_id, 'scenario':scenario,
                                   'native_payload_sha256':None if found is None else digest(found),
                                   'native_reuse':None if found is None else found['reuse']})
            records.append({'id':record_id, 'procedure_id':procedure['id'], 'payload':receipt,
                            'context_conditions':bound, 'scenarios':scenarios})
    return records, checks


def sepm_worker(records, directory):
    from sepm import MemoryConfig, SEPMService
    from sepm.models import SOPVersion, SOPMetadata, ProcedureGraph, ProcedureStep
    distribution = importlib.metadata.distribution('sepm')
    direct = json.loads(distribution.read_text('direct_url.json'))
    assert direct['vcs_info']['commit_id'] == PIN
    config = MemoryConfig(database_path=directory / 'sepm.sqlite')
    service = SEPMService(config=config)
    started = perf_counter()
    for record in records:
        payload = canonical(record['payload'])
        chunks = [payload[i:i+3500] for i in range(0, len(payload), 3500)]
        sop = SOPVersion(sop_id=record['id'], version=1,
            procedure=ProcedureGraph(steps=[ProcedureStep(step_id=str(i), instruction=part) for i,part in enumerate(chunks)]),
            metadata=SOPMetadata(title='Externally supplied validation receipt', task_family='scoped-revalidation-receipt',
                                 context_conditions=record['context_conditions'], tags=['external-receipt-storage-control']))
        # Direct existing storage API: no fabricated successful trials or promotion claims.
        service.store.commit_sop(sop, expected_version=None)
    write_seconds = perf_counter() - started
    service = SEPMService(config=config)  # Actual database reopened before reads.
    rows = []
    for record in records:
        for scenario in record['scenarios']:
            started = perf_counter()
            retrieved = service.retrieve_sops('Externally supplied validation receipt', limit=len(records),
                                               context_facts=set(scenario['context_facts']))
            seconds = perf_counter() - started
            if len(retrieved) > 1:
                raise AssertionError('Native exact conditions selected multiple receipt scopes')
            value = None
            if retrieved:
                assert retrieved[0].sop.sop_id == record['id']
                value = json.loads(''.join(s.instruction for s in sorted(retrieved[0].sop.procedure.steps, key=lambda s:int(s.step_id))))
            rows.append({'id':scenario['id'], 'payload_sha256':None if value is None else digest(value),
                         'reuse':None if value is None else value['reuse'], 'read_seconds':seconds,
                         'native_retrieval':[{'sop_id':r.sop.sop_id,'score':r.score,'features':r.features,'weights':r.weights} for r in retrieved]})
    import sepm.retrieval, sepm.storage, sepm.service
    return rows, {'system':'SEPM native storage and applicability', 'version':distribution.version, 'commit':PIN,
                  'apis':['SQLiteStore.commit_sop','SEPMService.retrieve_sops'],
                  'publication':'Externally supplied SOPVersion committed directly; causal/safety/promotion gates not evaluated.',
                  'selection':'Native context_conditions subset filtering, followed by native BM25/HashingEmbedder ranking; all eligible results requested.',
                  'package_source_sha256':{m.__name__:sha(m.__file__) for m in (sepm.retrieval,sepm.storage,sepm.service)},
                  'write_seconds':write_seconds}


def langgraph_worker(records, directory):
    from langgraph.store.sqlite import SqliteStore
    import langgraph.store.sqlite.base
    database = directory / 'langgraph.sqlite'
    connection = sqlite3.connect(str(database), check_same_thread=False, isolation_level=None)
    store = SqliteStore(connection)
    store.setup()
    namespace = ('revalidation-receipts',)
    started = perf_counter()
    for record in records:
        store.put(namespace, record['id'], {'payload':record['payload'], 'conditions':record['context_conditions']})
    write_seconds = perf_counter() - started
    connection.close()
    connection = sqlite3.connect(str(database), check_same_thread=False, isolation_level=None)
    store = SqliteStore(connection)
    rows = []
    for record in records:
        for scenario in record['scenarios']:
            started = perf_counter()
            stored = store.get(namespace, record['id'])
            # Explicit shared application filter; do not attribute this policy to LangGraph.
            value = stored.value['payload'] if stored is not None and set(stored.value['conditions']).issubset(scenario['context_facts']) else None
            rows.append({'id':scenario['id'], 'payload_sha256':None if value is None else digest(value),
                         'reuse':None if value is None else value['reuse'], 'read_seconds':perf_counter()-started})
    connection.close()
    return rows, {'system':'LangGraph SqliteStore plus application exact-binding filter',
                  'versions':{n:importlib.metadata.version(n) for n in ('langgraph-checkpoint-sqlite','langgraph-checkpoint','langchain-core')},
                  'apis':['SqliteStore.setup','SqliteStore.put','SqliteStore.get'],
                  'semantic_index':None, 'selection':'Application-supplied condition equality, exact public receipt key; no retrieval-quality evaluation.',
                  'package_source_sha256':{'langgraph.store.sqlite.base':sha(langgraph.store.sqlite.base.__file__)},
                  'write_seconds':write_seconds}


def worker(system):
    payload = json.load(sys.stdin)
    attempts = []
    def blocked(_socket, address):
        attempts.append(str(address))
        raise RuntimeError('Network disabled for existing-system controls')
    with tempfile.TemporaryDirectory(prefix='existing-revalidation-') as temporary:
        with patch.object(socket.socket, 'connect', blocked), patch.object(socket.socket, 'connect_ex', blocked):
            rows, provenance = {'sepm':sepm_worker, 'langgraph':langgraph_worker}[system](payload['records'], Path(temporary))
        stored_bytes = sum(p.stat().st_size for p in Path(temporary).rglob('*') if p.is_file())
    assert not attempts
    result = {'system':system, 'rows':rows, 'provenance':provenance, 'python':platform.python_version(),
              'network_attempts':attempts,'model_calls':0,'mlx_imported':any(n=='mlx' or n.startswith('mlx.') for n in sys.modules),
              'temporary_database_bytes':stored_bytes}
    print(json.dumps(result, allow_nan=False))


def main(output):
    selection_path = HERE / 'evidence/selection.json'
    selection = json.loads(selection_path.read_text())
    if output.exists():
        raise FileExistsError('Refusing to overwrite existing control evidence')
    output.mkdir(parents=True)
    protocol = {'schema':'existing-revalidation-controls-v1','created_at_utc':datetime.now(timezone.utc).isoformat(),
                'classification':'Post-selection mechanical storage/applicability parity; not an independent quality baseline.',
                'source_sha256':sha(__file__), 'selection_sha256':sha(selection_path),
                'scenarios':SCENARIOS, 'systems':['sepm','langgraph'],
                'scope':'60 selective-policy receipts, exact public binding epochs/scope/validator, positive and negative decisions; no selector retraining or new model/library task execution.'}
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2,sort_keys=True)+'\n')
    records, checks = prepare(selection)
    payload = {'records':records}
    expected = {r['id']:r for r in checks}
    systems = {}
    for system, executable in (('sepm',TRANSFER/'sepm/.venv/bin/python'),('langgraph',TRANSFER/'.venv/bin/python')):
        environment = dict(os.environ)
        environment.update({'PYTHONDONTWRITEBYTECODE':'1','LANGSMITH_TRACING':'false','LANGCHAIN_TRACING_V2':'false',
                            'MEM0_TELEMETRY':'False','HF_HUB_OFFLINE':'1','HF_HUB_DISABLE_TELEMETRY':'1'})
        run = subprocess.run([str(executable),str(Path(__file__).resolve()),'--worker',system],input=json.dumps(payload),
                             text=True,capture_output=True,check=True,env=environment,timeout=180)
        assert run.stderr == '', run.stderr
        result = json.loads(run.stdout)
        assert not result['mlx_imported'] and result['model_calls']==0 and result['network_attempts']==[]
        assert {r['id'] for r in result['rows']} == set(expected)
        for row in result['rows']:
            control = expected[row['id']]
            row['matches_native'] = row['payload_sha256']==control['native_payload_sha256'] and row['reuse']==control['native_reuse']
        assert all(row['matches_native'] for row in result['rows'])
        (output/(system+'.json')).write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
        systems[system] = {'comparisons':len(result['rows']),'matching':sum(r['matches_native'] for r in result['rows'])}
    summary = {'protocol_sha256':sha(output/'protocol.json'),'receipt_count':len(records),
               'positive_receipts':sum(r['payload']['reuse'] for r in records),
               'negative_receipts':sum(not r['payload']['reuse'] for r in records),
               'native_checks':checks, 'systems':systems,
               'input_payload_sha256':digest(payload), 'new_probe_executions':0,'model_calls':0}
    (output/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    assert sha(__file__) == protocol['source_sha256'] and sha(selection_path)==protocol['selection_sha256']
    print(json.dumps({k:v for k,v in summary.items() if k!='native_checks'},sort_keys=True))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker',choices=('sepm','langgraph'))
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
    elif args.output:
        main(args.output)
    else:
        parser.error('--output is required')
