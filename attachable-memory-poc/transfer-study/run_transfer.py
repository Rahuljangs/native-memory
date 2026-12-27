"""Frozen tool-use study. Fresh MLX state per turn; no external model service.

Identical visible inputs within one task are executed once and explicitly aliased.
This tests policies, not independent samples or backend speed. External stores
are evaluated through separately recorded exact candidate parity.
"""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import random
import time

from fixtures import (calibration_tasks, tasks, reset_task, public_task, public_manifest,
                      available_calls, execute, MAX_ACTIONS, canonical)

ROOT = Path(__file__).resolve().parents[1]
SYSTEM = (
    'You operate a local tool through JSON calls. Complete the user task using current project settings. '
    'Return exactly one JSON object containing a tool call and no other text. '
    'Inspection calls have NO arguments key: emit exactly {"tool":"get_contract"} or '
    '{"tool":"read_facts"}. Only run has an arguments object. Do not include order IDs, '
    'invoice IDs, or CSV data in run arguments: input:"attached" selects the supplied input. '
    'Saved memory may be partial or obsolete. Its depends_on bindings can be compared with the current '
    'source manifest. Do not assume that remembered facts or a tool schema remain valid after their '
    'bindings change. You may inspect the live tool contract and read current facts using the tools. '
    'Reuse valid information when it is sufficient. Do not invent an argument schema or guess a missing '
    'setting. For missing settings, first call read_facts, then abstain with the missing source IDs. '
    'A successful tool execution ends the task. You have at most three calls, including rejected calls.'
)
MAX_TOKENS = 192
SEED = 20261227


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')


def initial(task, memory):
    payload = {'task': public_task(task), 'source_manifest': public_manifest(task),
               'available_calls': available_calls(), 'saved_memory': memory}
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': canonical(payload)}]


def infer(backend, messages):
    started = time.perf_counter()
    tokens = list(backend.tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False,
                  add_generation_prompt=True, enable_thinking=False))
    if len(tokens)+MAX_TOKENS > backend.max_context_tokens:
        raise RuntimeError('Context overflow')
    state = backend.new_state()
    for offset in range(0, len(tokens)-1, backend.chunk_size):
        backend.prefill(state, tokens[offset:min(offset+backend.chunk_size, len(tokens)-1)])
    result = backend.generate(state, tokens[-1:], MAX_TOKENS)
    text = backend.tokenizer.decode(result.token_ids, skip_special_tokens=True).strip()
    elapsed = time.perf_counter()-started
    del state
    return {'text': text, 'token_ids': list(result.token_ids), 'input_tokens': len(tokens),
            'seconds': elapsed}


def parse(text):
    # Predeclared leniency: a single JSON code fence, but no prose/substring repair.
    value = text.strip()
    if value.startswith('```json\n') and value.endswith('\n```'):
        value = value[8:-4]
    elif value.startswith('```\n') and value.endswith('\n```'):
        value = value[4:-4]
    try:
        action = json.loads(value)
        return action if isinstance(action, dict) else {'tool': '__invalid_json_type__'}
    except (ValueError, TypeError):
        return {'tool': '__invalid_json__'}


def episode(backend, task, memory, policies, episode_id):
    session = reset_task(task)
    messages = initial(task, memory)
    turns = []
    result = None
    for turn in range(MAX_ACTIONS):
        generated = infer(backend, messages)
        action = parse(generated['text'])
        result = execute(session, action)
        turns.append({**generated, 'action': action, 'result': result})
        if result['terminal']:
            break
        messages.append({'role': 'assistant', 'content': generated['text']})
        # Never send evaluator correctness, private state, or expected output.
        messages.append({'role': 'user', 'content': canonical({'tool_observation': result['observation'],
                         'calls_remaining': MAX_ACTIONS-turn-1})})
    return {'episode_id': episode_id, 'task_id': task['id'], 'public_id': task['public_id'],
            'family': task['family'], 'condition': task['condition'],
            'independent_instance': task.get('independent_instance', task['id']), 'split': task['split'],
            'policies': policies, 'initial_messages': initial(task, memory), 'turns': turns,
            'success': bool(result and result['success']), 'expected': task['hidden_expected'],
            'call_count': len(turns), 'model_seconds': sum(t['seconds'] for t in turns)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--candidates', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--split', choices=['build', 'heldout'], required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    model = next(m for m in config['models'] if m['name'] == args.model)
    directory = Path(args.output)
    if directory.exists():
        raise SystemExit('Refusing to overwrite a run')
    candidates = json.loads(Path(args.candidates).read_text())
    by_task = {}
    for row in candidates['rows']:
        if row['system'] == 'json':
            by_task.setdefault(row['id'], {})[row['policy']] = row['memory']
    selected = calibration_tasks() if args.split == 'build' else tasks()
    jobs = []
    for task in selected:
        payloads = {'none': None, **by_task[task['id']]}
        groups = {}
        for policy, memory in payloads.items():
            key = hashlib.sha256(canonical(initial(task, memory)).encode()).hexdigest()
            groups.setdefault(key, {'memory': memory, 'policies': []})['policies'].append(policy)
        for key, group in groups.items():
            jobs.append((task, group['memory'], group['policies'], key))
    random.Random(SEED).shuffle(jobs)
    source_paths = [Path(__file__), Path(__file__).with_name('fixtures.py'),
                    Path(__file__).with_name('materialize.py'),
                    ROOT/'src/attachable_memory/store.py']
    frozen = {str(path.relative_to(ROOT)): sha(path) for path in source_paths}
    with open(config['gpu_lock'], 'a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        directory.mkdir(parents=True)
        protocol = {'model': model['name'], 'model_ref': model['ref'], 'split': args.split,
                    'system_prompt': SYSTEM, 'max_new_tokens': MAX_TOKENS, 'max_actions': MAX_ACTIONS,
                    'decoding': 'greedy; enable_thinking=False; fresh state per call',
                    'parser': 'complete JSON object; optional single JSON/plain code fence; no substring repair',
                    'order_seed': SEED, 'source_hashes': frozen,
                    'candidate_sha256': sha(args.candidates), 'unique_episodes': len(jobs),
                    'policy_cases': len(selected)*4,
                    'aliases': 'Exact initial-message equality within one task only; one shared trace. Not independent repetitions.',
                    'job_order': [{'task_id': t['id'], 'policies': p, 'episode_id': key} for t, _, p, key in jobs]}
        write(directory/'protocol.json', protocol)
        from contextloft.mlx_backend import MLXBackend
        started = time.perf_counter()
        backend = MLXBackend(model['path'])
        write(directory/'environment.json', {'startup_seconds': time.perf_counter()-started,
              'model_ref': model['ref'], 'architecture': backend.identity['model_class'],
              'versions': backend.identity['versions'], 'timing_limit': 'Shared M4 Pro desktop; descriptive only.'})
        rows = []
        with (directory/'episodes.jsonl').open('x') as stream:
            for index, (task, memory, policies, key) in enumerate(jobs):
                for relative, digest in frozen.items():
                    if sha(ROOT/relative) != digest:
                        raise RuntimeError('Frozen source changed: '+relative)
                row = episode(backend, task, memory, policies, key)
                stream.write(json.dumps(row, ensure_ascii=False)+'\n')
                stream.flush()
                rows.append(row)
                print(json.dumps({'model': args.model, 'split': args.split, 'done': index+1,
                      'total': len(jobs), 'task': task['public_id'], 'policies': policies,
                      'correct': row['success'], 'calls': row['call_count']}), flush=True)
        write(directory/'summary.json', {'completed': True, 'unique_episodes': len(rows),
              'model_calls': sum(row['call_count'] for row in rows),
              'policies': {p: {'correct': sum(r['success'] for r in rows if p in r['policies']),
                               'cases': sum(p in r['policies'] for r in rows),
                               'calls': sum(r['call_count'] for r in rows if p in r['policies'])}
                           for p in ('none', 'raw', 'whole', 'components')}})


if __name__ == '__main__':
    main()
