"""Deterministic offline analysis over the checked .nmem study receipts."""
from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path
from random import Random
from statistics import mean

import external_controls
import verify_grid
import verify_policy
from collect import EV, SPLITS, read, sha
from experiment import units
from replay_math import reference_features
from selector import SEEDS, nearest, matched

FAMILIES = SPLITS['eval']
METRICS = ('correct', 'wrong', 'rejection', 'appropriate', 'unnecessary')


def counts(rows, action):
    tally = Counter(row[action] for row in rows)
    assert set(tally) <= set(METRICS)
    return {**{k: tally[k] for k in METRICS}, 'unsafe': tally['wrong'] + tally['rejection'],
            'executed': tally['correct'] + tally['wrong'] + tally['rejection']}


def summary(rows, banks):
    first, repeat = counts(rows, 'first'), counts(rows, 'repeat')
    assert first == repeat
    prepares = 0 if rows[0]['arm'] in ('raw', 'retire') else banks * 6
    new = sum(len(r['new']) for r in rows)
    charge = prepares + new + first['executed']
    value = {'queries': len(rows), 'first': first, 'repeat': repeat, 'preparation': prepares,
             'cache_reads': sum(len(r['plan']) for r in rows),
             'consumed': sum(len(r['used']) for r in rows), 'acquisitions': new,
             'fallbacks': sum(r['fallback'] for r in rows), 'calls': charge,
             'two_pass_calls': charge + repeat['executed']}
    if 'auto' in rows[0]:
        value['guarded_repeat'] = counts(rows, 'auto')
        value['guarded_calls'] = charge + value['guarded_repeat']['executed']
        value['retired'] = sum(r['guarded']['retired'] for r in rows)
    return value


def cluster_key(row):
    family, _, _, name = row['unit'].split('/')
    return family, name


def interval(rows, left, right):
    """Paired percentage-point differences with procedure nested in family."""
    def key(row):
        return row['unit'], row['index']
    by_id = {key(r): r for r in rows if r['arm'] == right}
    groups = {f: defaultdict(list) for f in FAMILIES}
    measures = {'correct': {'correct'}, 'unsafe': {'wrong', 'rejection'}, 'unnecessary': {'unnecessary'}}
    for r in rows:
        if r['arm'] == left:
            family, name = cluster_key(r)
            other = by_id.pop(key(r))
            groups[family][name].append([int(r['first'] in labels) - int(other['first'] in labels)
                                         for labels in measures.values()])
    assert not by_id and all(len(group) == 10 for group in groups.values())
    totals = {family: [[len(items), *map(sum, zip(*items))] for items in group.values()]
              for family, group in groups.items()}
    rng = Random(61227)
    trials = [[] for _ in measures]
    for _ in range(5000):
        sample = []
        for family in rng.choices(FAMILIES, k=len(FAMILIES)):
            sample.extend(rng.choices(totals[family], k=len(totals[family])))
        n, *deltas = map(sum, zip(*sample))
        for dest, delta in zip(trials, deltas):
            dest.append(100 * delta / n)
    n, *point = map(sum, zip(*(row for group in totals.values() for row in group)))
    # Nearest-rank percentiles, with 1-based ranks 125 and 4875.
    return {m: {'delta_pp': round(100*x/n, 3), 'interval_pp': [round(sorted(t)[i], 3)
            for i in (124, 4874)]} for m, x, t in zip(measures, point, trials)}


@reference_features()
def matched_width(cases, rows):
    """Exploratory control. Ignore the signature when choosing probe identities.

    Use exactly the boundary arm's planned count for each query, then charge
    acquisitions independently. The count itself still carries class information.
    """
    boundary = {(r['unit'], r['index']): r for r in rows if r['arm'] == 'boundary'}
    derived, switches = [], Counter()
    for u in cases:
        cache = {}
        for i in u['eligible']:
            ref = boundary[u['id'], i]
            ranking = nearest(u['proc']['queries'][i-6], [b['input'] for b in u['bank']])
            planned = ranking[:len(ref['plan'])]
            used, fresh = [], []
            failure = next((j for j in planned if cache.get(j) is False), None)
            for j in (planned if failure is None else [failure]):
                if j not in cache:
                    entry = u['bank'][j]
                    cache[j] = matched(entry['expected'], u['target'][int(entry['id'])]['observation'])
                    fresh.append(j)
                used.append(j)
                if not cache[j]:
                    break
            obs = u['target'][i]['observation']
            ok = matched(u['original'][i]['observation']['result'], obs)
            if cache[used[-1]]:
                label = 'correct' if ok else ('wrong' if obs['accepted'] else 'rejection')
            else:
                label = 'unnecessary' if ok else 'appropriate'
            if label != ref['first']:
                switches[label + '_to_' + ref['first']] += 1
            derived.append({'arm': 'width', 'first': label, 'repeat': label, 'fallback': False,
                            'used': used, 'new': fresh, 'plan': planned})
    return {'nearest_same_planned_width': summary(derived, len(cases)),
            'changes_from_width_to_boundary': dict(switches)}


def build():
    audit = verify_policy.verify()
    systems = external_controls.verify()
    grid = verify_grid.verify()
    results = read('results.json')
    rows, storage = results['rows'], results['storage']
    cases = list(units(read('eval-grid.json')))
    scopes = {}
    for family in ['all', *FAMILIES]:
        def include(item):
            return family == 'all' or item['unit'].split('/')[0] == family
        num_units = sum(family == 'all' or u['family'] == family for u in cases)
        groups = defaultdict(list)
        for r in rows:
            if include(r):
                groups[r['arm']].append(r)
        scores = {arm: summary(data, num_units) for arm, data in groups.items()}
        for arm, score in scores.items():
            if 'retired' in score:
                for auto in (False, True):
                    stats = [s for s in storage if include(s) and s['auto'] == auto and s['arm'] == arm]
                    assert sum(s['cache_puts'] for s in stats) == score['acquisitions']
                    assert sum(s['cache_lookups'] for s in stats) == score['consumed']
                    score['guarded_files' if auto else 'plain_files'] = {
                        k: sum(s[k] for s in stats) for k in ('nmem_bytes', 'json_bytes')}
        scopes[family] = scores
    overall = scopes['all']
    left, right = overall['boundary'], overall['full']
    transients = [t for t in results['transient'] if t['auto']]
    unique_failures = {(r['unit'], r['index']) for r in rows if r.get('guarded', {}).get('retired')}
    random = [overall['random_' + str(seed)] for seed in SEEDS]
    random_stats = {}
    for metric in ('acquisitions', 'correct', 'unsafe', 'unnecessary', 'calls'):
        values = [r.get(metric, r['first'].get(metric)) for r in random]
        random_stats[metric] = [min(values), mean(values), max(values)]
    return {'audit': audit, 'grid': grid, 'controls': systems, 'scores': scopes,
            'source_sha256': {n: sha(Path(__file__).with_name(n)) for n in
                              ('analyze.py', 'verify_policy.py', 'verify_grid.py', 'external_controls.py', 'replay_math.py')},
            'systems_sha256': sha(EV / 'systems.json'),
            'random_min_mean_max': random_stats,
            'trace': {'old_bank_entries': sum(len(u['bank']) for u in cases),
                      'affected_or_unknown': sum(sum(u['affected']) for u in cases)},
            'paired_boundary_minus_nearest': interval(rows, 'boundary', 'nearest'),
            'additional_width_control': matched_width(cases, rows),
            'first_call_reduction_percent': round(100 * (1-left['calls']/right['calls']), 3),
            'passes_practical_target': (left['calls'] <= 0.75 * right['calls']
                and left['first']['unsafe'] <= right['first']['unsafe']
                and left['first']['correct'] >= right['first']['correct']),
            'unique_retired_query_transitions': len(unique_failures),
            'transient': {'pairs': len(transients), 'guarded_recoveries': sum(t['recovered'] for t in transients),
                          'plain_recoveries': sum(t['recovered'] for t in results['transient'] if not t['auto'])}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    data = build()
    path = EV / 'analysis.json'
    rendered = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n'
    if args.check:
        if path.read_text() != rendered:
            raise ValueError('Analysis differs from the checked evidence')
    else:
        path.write_text(rendered)
    print(json.dumps({k: v for k, v in data.items() if k not in ('scores', 'audit', 'source_sha256')}, indent=2))
