"""Post-observation standard-interface ablation; actual .nmem candidates and MLX calls."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'transfer-study'))
from fixtures import calibration_tasks, tasks, reset_task, public_task, public_manifest, execute, MAX_ACTIONS
from interface import ToolInterface, InvalidCall, canonical, fingerprint, parse_call
from constrained import generate

SYSTEM = ('Complete the user task using current project settings. Return exactly one JSON tool call and no other text. '
          'Every call has exactly tool and arguments, including empty arguments for inspection. Follow tool_call_schema '
          '(standard JSON Schema): enum means choose one scalar value, not the list. Memory may be partial or obsolete. '
          'Compare its depends_on bindings with source_manifest. Inspect the current contract or read current facts '
          'when needed; reuse valid information when sufficient. Never invent settings. If read_facts confirms a '
          'required setting is missing, abstain with those source IDs. A successful execution ends the task, even '
          'when its result is wrong for the project. At most three calls, including rejected calls.')
SEED = 20261227
MAX_TOKENS = 192


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def initial(task, memory):
    interface = ToolInterface(public_task(task), public_manifest(task), memory)
    return interface, [{'role': 'system', 'content': SYSTEM},
                       {'role': 'user', 'content': canonical(interface.prompt_payload())}]


def episode(backend, task, memory, policies, episode_id, mode):
    interface, messages = initial(task, memory)
    initial_messages = list(messages)
    session = reset_task(task)
    turns = []
    for turn in range(MAX_ACTIONS):
        allowed = interface.allowed_calls()
        generated = generate(backend, messages, mode=mode, allowed_calls=allowed, max_tokens=MAX_TOKENS)
        call = parse_call(generated['text'])
        try:
            legacy = interface.to_legacy_action(call)
            interface_valid = True
        except InvalidCall:
            legacy, interface_valid = {'tool': '__invalid_interface__'}, False
        # Rejected standardized calls consume the same executor budget. No repair.
        result = execute(session, legacy)
        if not interface_valid:
            result['observation'] = {'error': 'call_violates_exposed_json_schema'}
        observation = interface.observe(result['observation'])
        turns.append({**generated, 'call': call, 'legacy_action': legacy,
                      'interface_valid': interface_valid, 'allowed_calls': allowed,
                      'messages_sha256': fingerprint(messages), 'result': result,
                      'public_observation': observation})
        if result['terminal']:
            break
        messages += [{'role': 'assistant', 'content': generated['text']},
                     {'role': 'user', 'content': canonical({'tool_observation': observation,
                        'tool_call_schema': interface.action_schema(), 'calls_remaining': MAX_ACTIONS-turn-1})}]
    return {'episode_id': episode_id, 'mode': mode, 'task_id': task['id'], 'public_id': task['public_id'],
            'family': task['family'], 'condition': task['condition'],
            'independent_instance': task.get('independent_instance', task['id']), 'split': task['split'],
            'policies': policies, 'initial_messages': initial_messages, 'turns': turns,
            'success': result['success'], 'expected': task['hidden_expected'], 'call_count': len(turns),
            'model_seconds': sum(t['seconds'] for t in turns)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--candidates', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--split', choices=['build', 'heldout'], required=True)
    parser.add_argument('--modes', nargs='+', choices=['prompt_only', 'constrained'], required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    directory = Path(args.output)
    if directory.exists():
        raise SystemExit('Refusing to overwrite evidence')
    if len(args.modes) != len(set(args.modes)):
        raise ValueError('Duplicate modes')
    config = json.loads(Path(args.config).read_text())
    model = next(m for m in config['models'] if m['name'] == args.model)
    candidate = json.loads(Path(args.candidates).read_text())
    by_task = {}
    controls = {}
    for row in candidate['rows']:
        if row['system'] == 'nmem':
            by_task.setdefault(row['id'], {})[row['policy']] = row['memory']
        elif row['system'] == 'json':
            controls[(row['id'], row['policy'])] = row['memory']
    for task_id, memories in by_task.items():
        assert set(memories) == {'raw', 'whole', 'components'}
        for policy, memory in memories.items():
            assert memory == controls[(task_id, policy)]
    selected = calibration_tasks() if args.split == 'build' else tasks()
    jobs = []
    for task in selected:
        for mode in args.modes:
            groups = {}
            for policy, memory in {'none': None, **by_task[task['id']]}.items():
                _, messages = initial(task, memory)
                key = fingerprint({'mode': mode, 'messages': messages})
                group = groups.setdefault(key, {'memory': memory, 'policies': []})
                group['policies'].append(policy)
            for key, group in groups.items():
                jobs.append((task, group['memory'], group['policies'], key, mode))
    random.Random(SEED).shuffle(jobs)
    sources = [Path(__file__), Path(__file__).with_name('interface.py'), Path(__file__).with_name('constrained.py'),
               ROOT/'transfer-study/fixtures.py', ROOT/'transfer-study/materialize.py', ROOT/'src/attachable_memory/store.py']
    frozen = {str(p.relative_to(ROOT)): sha(p) for p in sources}
    with open(config['gpu_lock'], 'a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        directory.mkdir(parents=True)
        write(directory/'protocol.json', {'model': model['name'], 'model_ref': model['ref'], 'split': args.split,
            'modes': args.modes, 'system_prompt': SYSTEM, 'max_new_tokens': MAX_TOKENS, 'max_actions': MAX_ACTIONS,
            'order_seed': SEED, 'source_hashes': frozen, 'candidate_sha256': sha(args.candidates),
            'memory_store': 'actual .nmem candidate receipts; separately verified JSON payload parity',
            'unique_episodes': len(jobs), 'policy_cases': len(selected)*4*len(args.modes),
            'design': 'Post-observation interface ablation on previously evaluated synthetic cases. Same standard schema and action availability in both decoder arms. Not fresh unseen tasks.',
            'availability_change': 'run only available after a remembered or observed public schema. Original study did not have this restriction; differences from original are a bundle, not a pure decoder effect.',
            'aliases': 'Exact initial messages within same task AND decoder mode only. Shared trace, not independent repetitions.',
            'job_order': [{'task_id': t['id'], 'mode': m, 'policies': p, 'episode_id': k} for t, _, p, k, m in jobs]})
        from contextloft.mlx_backend import MLXBackend
        started = time.perf_counter()
        backend = MLXBackend(model['path'])
        write(directory/'environment.json', {'startup_seconds': time.perf_counter()-started,
              'model_ref': model['ref'], 'architecture': backend.identity['model_class'],
              'versions': backend.identity['versions'], 'timing_limit': 'Shared M4 Pro desktop; descriptive only.'})
        rows = []
        with (directory/'episodes.jsonl').open('x') as stream:
            for index, (task, memory, policies, key, mode) in enumerate(jobs):
                for relative, expected in frozen.items():
                    if sha(ROOT/relative) != expected:
                        raise RuntimeError('Frozen source changed: '+relative)
                row = episode(backend, task, memory, policies, key, mode)
                stream.write(json.dumps(row, ensure_ascii=False)+'\n')
                stream.flush()
                rows.append(row)
                print(json.dumps({'model': args.model, 'mode': mode, 'split': args.split, 'done': index+1,
                    'total': len(jobs), 'correct': row['success'], 'calls': row['call_count']}), flush=True)
        write(directory/'summary.json', {'completed': True, 'unique_episodes': len(rows),
            'model_calls': sum(r['call_count'] for r in rows),
            'modes': {mode: {policy: {'correct': sum(r['success'] for r in rows if r['mode']==mode and policy in r['policies']),
                       'cases': sum(r['mode']==mode and policy in r['policies'] for r in rows),
                       'calls': sum(r['call_count'] for r in rows if r['mode']==mode and policy in r['policies'])}
                       for policy in ('none','raw','whole','components')} for mode in args.modes}})


if __name__ == '__main__':
    main()
