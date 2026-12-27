"""Frozen generic probe selection. Inputs and selected observations only, no task gold."""
from copy import deepcopy
import hashlib
import json
import math
import random

BUDGETS = (1, 2, 4, 6)
RANDOM_SEED = 271828


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)


def features(value, prefix='$'):
    """Content-independent structural features, with signed-log numeric values."""
    result = {prefix + ':type=' + type(value).__name__: 1.0}
    if isinstance(value, dict):
        result[prefix + ':length'] = math.log1p(len(value))
        for key, item in sorted(value.items()):
            result.update(features(item, prefix + '.' + key))
    elif isinstance(value, list):
        result[prefix + ':length'] = math.log1p(len(value))
        for index, item in enumerate(value):
            result.update(features(item, prefix + '[' + str(index) + ']'))
    elif type(value) in (int, float):
        result[prefix + ':number'] = math.copysign(math.log1p(abs(value)), value)
    elif isinstance(value, str):
        result[prefix + ':length'] = math.log1p(len(value))
        result[prefix + ':digits'] = sum(ch.isdigit() for ch in value) / max(1, len(value))
    elif isinstance(value, bool):
        result[prefix + ':bool'] = float(value)
    return result


def order(query, inputs, method):
    if len(inputs) != 6:
        raise ValueError('The frozen experiment requires exactly six old-success probe inputs')
    if method == 'random':
        result = list(range(6))
        random.Random(RANDOM_SEED).shuffle(result)
        return result
    if method == 'all':
        return list(range(6))
    if method != 'nearest':
        raise ValueError('Unknown probe selection method')
    vectors = [features(query)] + [features(item) for item in inputs]
    keys = sorted(set().union(*(v.keys() for v in vectors)))
    scales = {key: max(1.0, *(abs(v.get(key, 0)) for v in vectors)) for key in keys}
    distances = [sum(abs(v.get(k, 0)-vectors[0].get(k, 0))/scales[k] for k in keys) for v in vectors[1:]]
    # Hash INPUT CONTENT for deterministic distance ties, never procedure ID,
    # family, author category, source order, current output, or oracle.
    return sorted(range(6), key=lambda i: (distances[i], hashlib.sha256(canonical(inputs[i]).encode()).hexdigest()))


def scope(query, method, budget):
    # Exact query binding is deliberate: similarity-selected evidence is NOT a
    # proof that every input in a feature bin works. Only exact repeats hit.
    return {'schema': 'exact-query-scope-v1', 'input_sha256': hashlib.sha256(canonical(query).encode()).hexdigest(),
            'method': method, 'budget': budget}


def validate(query, old_bank, observe, *, method, budget):
    """observe(index) is the sole target-data capability and each call is charged.

    old_bank holds old inputs/results, not private labels. The callback supplies
    only the selected target observation. Selection does not inspect code,
    migration metadata, task IDs, library names or downstream results.
    """
    if budget not in BUDGETS:
        raise ValueError('Unknown budget')
    ranking = order(query, [row['input'] for row in old_bank], method)
    probes = []
    for index in ranking[:budget]:
        observation = observe(index)
        probe = {'id': 'probe-' + str(index), 'input': deepcopy(old_bank[index]['input']),
                 'expected': deepcopy(old_bank[index]['result']), 'observation': deepcopy(observation)}
        probes.append(probe)
        if not observation['accepted'] or canonical(observation['result']) != canonical(probe['expected']):
            break
    return {'reuse': all(p['observation']['accepted'] and canonical(p['observation']['result']) == canonical(p['expected']) for p in probes),
            'probes': probes, 'ranked_indices': ranking, 'scope': scope(query, method, budget)}


def loss(rows):
    return 10 * sum(row['unsafe_reuse'] for row in rows) + sum(row['unnecessary_abstention'] for row in rows) + .05 * sum(row['probe_calls'] for row in rows)


def choose_budget(training_rows):
    """Only caller-provided training-family rows; held-out rows must be excluded."""
    scores = {budget: loss([r for r in training_rows if r['budget'] == budget]) for budget in BUDGETS}
    if any(not any(r['budget'] == b for r in training_rows) for b in BUDGETS):
        raise ValueError('Missing training budget')
    return min(BUDGETS, key=lambda b: (scores[b], b)), scores
