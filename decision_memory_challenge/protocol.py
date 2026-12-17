"""Prespecified candidate search and independent held-out measurements."""
from __future__ import annotations

import math

RENDERINGS = ('raw', 'canonical', 'materialized')
BASELINE = {'rendering': 'raw', 'head': 'full', 'cleanup': 'standard', 'integrity': 'always', 'ordering': 'input', 'mode': 'disk'}
HEAD_ONLY = {**BASELINE, 'head': 'selected'}
RAW_FAST = {**HEAD_ONLY, 'cleanup': 'refcount'}
CANDIDATES = {'baseline': BASELINE, **{
    f'{rendering}_{ordering}': {**RAW_FAST, 'rendering': rendering, 'ordering': ordering, 'integrity': 'session'}
    for rendering in RENDERINGS for ordering in ('input', 'sorted')
}}
NO_FULL = {**BASELINE, 'rendering': 'empty', 'mode': 'full'}
NO_FAST = {**RAW_FAST, 'rendering': 'empty', 'mode': 'full'}


def methods(phase, selection=None):
    if phase == 'development':
        return {**CANDIDATES, 'head_only': HEAD_ONLY, 'no_memory_full': NO_FULL, 'no_memory_fast': NO_FAST}
    if phase != 'holdout' or selection not in CANDIDATES:
        raise ValueError('Held-out methods require a frozen development choice')
    chosen = CANDIDATES[selection]
    return {'baseline': BASELINE, 'head_only': HEAD_ONLY, 'raw_fast': RAW_FAST,
            'optimized': chosen, 'optimized_recheck': {**chosen, 'integrity': 'always'},
            'fresh_optimized': {**chosen, 'mode': 'full', 'integrity': 'always'},
            'no_memory_full': NO_FULL, 'no_memory_fast': NO_FAST}


def store_key(config):
    return '_'.join(config[k] for k in ('rendering', 'head', 'cleanup', 'integrity'))


def option_order(options, config, rotation=0):
    if len(options) != 4 or len(set(options)) != 4 or not 0 <= rotation < 4:
        raise ValueError('Exactly four distinct options and a valid cyclic rotation are required')
    order = [(i + rotation) % 4 for i in range(4)]
    if config['ordering'] == 'sorted':
        order.sort(key=lambda i: options[i])
    return order


def canonical_answer(answer, order):
    p = answer['probabilities']
    if sorted(order) != [0, 1, 2, 3] or len(p) != 4:
        raise ValueError('Malformed distribution/order')
    if any(not math.isfinite(x) or x < 0 or x > 1 for x in p) or abs(sum(p)-1) > 1e-8:
        raise ValueError('Invalid probabilities')
    values = [0.] * 4
    for i, j in enumerate(order): values[j] = p[i]
    return {'probabilities': values, 'predicted_index': order[answer['index']]}


def accuracy_plan(dataset, phase):
    names = list(methods('development')) if phase == 'development' else list(methods('holdout', 'baseline'))
    rows = []
    for i, case in enumerate(dataset['cases']):
        order = names[i % len(names):] + names[:i % len(names)]
        rows.append({'case_id': case['id'], 'rotation': 0, 'order': order})
    if phase == 'holdout':
        # Four cases/domain fixed by input order, before any model result.
        counts = {}
        for case in dataset['cases']:
            domain = case['domain']; counts[domain] = counts.get(domain, 0) + 1
            if counts[domain] <= 4:
                for rotation in (1, 2, 3):
                    rows.append({'case_id': case['id'], 'rotation': rotation,
                                 'order': ['baseline', 'optimized'] if rotation % 2 else ['optimized', 'baseline']})
    return rows


def parity_ids(dataset):
    result = []
    for domain in dict.fromkeys(c['domain'] for c in dataset['cases']):
        cases = [c for c in dataset['cases'] if c['domain'] == domain]
        chosen = [cases[0], next(c for c in cases if 'counterfactual' in c['category']), cases[-1]]
        if len({c['id'] for c in chosen}) != 3:
            raise ValueError('Parity sampling needs distinct default, counterfactual and final unknown cases')
        result.extend(c['id'] for c in chosen)
    return result


def timing_plan(dataset):
    names = ['baseline', 'head_only', 'raw_fast', 'optimized', 'optimized_recheck', 'no_memory_full', 'no_memory_fast']
    plans = []
    for i, case in enumerate(dataset['cases']):
        order = names[i % len(names):] + names[:i % len(names)]
        for repetition, current in enumerate((order, list(reversed(order)))):
            plans.append({'case_id': case['id'], 'repetition': repetition, 'order': current})
    return plans


def signature(answer):
    # Capturing diagnostic full logprobs does not change the measured API contract.
    return {k: v for k, v in answer.items() if k not in
            ('full_probability_sha256', 'full_probability_shape', 'full_logprobs')}


def select_candidate(metrics):
    if set(metrics) != set(CANDIDATES):
        raise ValueError('All prespecified candidates must be evaluated')
    # No test labels or timing noise enter selection. A stable tie break is frozen.
    def key(name):
        m = metrics[name]
        return (-m['correct'], math.inf if m['nll'] is None else m['nll'],
                m['mean_memory_tokens'], name)
    return min(CANDIDATES, key=key)
