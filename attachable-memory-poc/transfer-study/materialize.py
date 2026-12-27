"""Persist and read matched JSON/.nmem candidates before model inference."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import time

from attachable_memory import MemoryFile
from fixtures import build_memories, calibration_tasks, tasks, public_manifest, public_task, canonical


def visible(note, components=None):
    result = {key: deepcopy(note[key]) for key in ('id', 'family', 'text')}
    result['components'] = deepcopy(note['components'] if components is None else components)
    return result if result['components'] else None


def filtered(note, manifest, policy):
    def valid(deps):
        return all(manifest.get(key) == binding for key, binding in deps.items())
    if policy == 'raw':
        return visible(note)
    if policy == 'whole':
        return visible(note) if valid(note['depends_on']) else None
    if policy == 'components':
        return visible(note, {key: value for key, value in note['components'].items()
                              if valid(value['depends_on'])})
    raise ValueError(policy)


def prepare():
    notes = {note['family']: note for note in build_memories()}
    bases = {task['family']: public_manifest(task) for task in calibration_tasks()}
    rows = []
    with tempfile.TemporaryDirectory(prefix='nmem-transfer-') as directory:
        directory = Path(directory)
        for index, task in enumerate(calibration_tasks() + tasks()):
            note, base, current = notes[task['family']], bases[task['family']], public_manifest(task)
            # JSON is a real persisted snapshot, read again after updates.
            path = directory / 'control.json'
            started = time.perf_counter()
            path.write_text(canonical({'note': note, 'sources': base}))
            json_setup = time.perf_counter() - started
            started = time.perf_counter()
            document = json.loads(path.read_text())
            document['sources'] = current
            path.write_text(canonical(document))
            json_update = time.perf_counter() - started
            with MemoryFile(directory / f'{index}.nmem') as memory:
                started = time.perf_counter()
                for key, binding in base.items():
                    memory.put(key, binding, scope='sources', source='public-manifest')
                memory.put('raw-note', note, scope='notes')
                objects = {'whole': visible(note), **note['components']}
                dependencies = {'whole': note['depends_on'], **{
                    key: component['depends_on'] for key, component in note['components'].items()}}
                for key, obj in objects.items():
                    _, deps = memory.view_snapshot(scope='sources', keys=sorted(dependencies[key]))
                    assert memory.put_view_artifact(key, canonical(obj).encode(), {}, deps)
                native_setup = time.perf_counter() - started
                started = time.perf_counter()
                for key, binding in current.items():
                    if binding['status'] == 'missing':
                        memory.delete(key, scope='sources')
                    elif binding != base.get(key):
                        memory.put(key, binding, scope='sources', source='public-manifest')
                native_update = time.perf_counter() - started
                for policy in ('raw', 'whole', 'components'):
                    started = time.perf_counter()
                    control = json.loads(path.read_text())
                    candidate = filtered(control['note'], control['sources'], policy)
                    rows.append({'id': task['id'], 'public_id': task['public_id'], 'split': task['split'],
                                 'system': 'json', 'policy': policy, 'memory': candidate,
                                 'read_seconds': time.perf_counter()-started,
                                 'update_seconds': json_update, 'setup_seconds': json_setup})
                    started = time.perf_counter()
                    if policy == 'raw':
                        native = visible(memory.snapshot(scope='notes').records[0]['value'])
                    else:
                        found = {}
                        for key in (['whole'] if policy == 'whole' else list(note['components'])):
                            _, deps = memory.view_snapshot(scope='sources', keys=sorted(dependencies[key]))
                            result = memory.get_view_artifact(key, deps)
                            if result is not None:
                                found[key] = json.loads(result['payload'])
                        native = found.get('whole') if policy == 'whole' else visible(note, found)
                    elapsed = time.perf_counter()-started
                    assert native == candidate, (task['id'], policy)
                    rows.append({'id': task['id'], 'public_id': task['public_id'], 'split': task['split'],
                                 'system': 'nmem', 'policy': policy, 'memory': native,
                                 'read_seconds': elapsed, 'update_seconds': native_update,
                                 'setup_seconds': native_setup, 'json_exact_payload_parity': True})
    return {'notes': list(notes.values()), 'rows': rows,
            'tasks': [{'id': task['id'], 'public_task': public_task(task), 'manifest': public_manifest(task)}
                      for task in calibration_tasks()+tasks()],
            'timing_scope': 'Single local run, JSON without fsync versus SQLite FULL sync; no speed superiority claim.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    path = Path(args.output)
    if path.exists():
        raise SystemExit('Refusing to overwrite evidence')
    path.parent.mkdir(parents=True, exist_ok=True)
    result = prepare()
    path.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({'rows': len(result['rows']), 'json_nmem_parity': True}))
