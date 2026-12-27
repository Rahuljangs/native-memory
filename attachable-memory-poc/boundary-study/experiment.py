"""Freeze -> collect dev -> tune -> collect eval -> materialize both repeat arms."""
from collections import Counter
from itertools import pairwise
import sys
import tempfile
from pathlib import Path

from collect import FAMILIES, SPLITS, EV, check_freeze, read, save, sha, now
from selector import CAPS, SEEDS, digest, matched, plan, select
from paired_host import run_host


def units(grid):
    """Old successful calls alone decide the population. No target for eligibility."""
    runs = {(r['family'], r['version'], r['pass']): r for r in grid['runs']}
    for family in SPLITS[grid['split']]:
        spec = FAMILIES[family]
        for v0, v1 in pairwise(spec['versions']):
            old = runs[family, v0, 0]
            target = runs[family, v1, 0]
            repeat = runs[family, v1, 1]
            env = {key: target[key] for key in ('family', 'version', 'installed', 'python', 'platform', 'machine')}
            env['sources_sha256'] = digest(target['sources'])
            for proc in spec['procedures']:
                name = proc['name']
                original = old['results'][name]
                valid = [i for i, r in enumerate(original) if r['observation']['accepted']]
                bank = [{'id': str(i), 'input': proc['bank'][i],
                         'expected': original[i]['observation']['result']} for i in valid if i < 6]
                eligible = [i for i in valid if i >= 6] if len(bank) >= 2 else []
                affected = []
                for entry in bank:
                    files = original[int(entry['id'])]['trace']
                    affected.append(not files or any(old['sources'][key] != target['sources'].get(key)
                                                     for key in files))
                yield {'id': f'{family}/{v0}/{v1}/{name}', 'family': family, 'env': env,
                       'proc': proc, 'bank': bank, 'affected': affected, 'eligible': eligible,
                       'original': original, 'target': target['results'][name],
                       'repeat': repeat['results'][name]}


def decisions(unit, method, cap, seed):
    """No downstream labels or observations enter planning or validation."""
    bank, cache = unit['bank'], {}

    def observe(index):
        return unit['target'][int(bank[index]['id'])]['observation']

    for i in unit['eligible']:
        query = unit['proc']['queries'][i - 6]
        if method in ('raw', 'retire'):
            yield i, {'plan': [], 'used': [], 'new': [], 'fallback': False, 'reuse': method == 'raw'}, []
            continue
        indices, fallback = plan(method, cap, seed, query, bank, unit['affected'])
        used, new, reuse = select(indices, bank, cache, observe)
        probes = [{**bank[j], 'observation': cache[j]} for j in used]
        yield i, {'plan': indices, 'used': used, 'new': new, 'fallback': fallback,
                  'reuse': reuse}, probes


def outcome(reference, available, executed):
    if executed is None:
        return 'unnecessary' if matched(reference, available) else 'appropriate'
    assert executed == available
    if not executed['accepted']:
        return 'rejection'
    return 'correct' if matched(reference, executed) else 'wrong'


def score_dev(dev, method, cap, seed):
    totals = Counter()
    for unit in dev:
        for i, d, _ in decisions(unit, method, cap, seed):
            observed = unit['target'][i]['observation']
            label = outcome(unit['original'][i]['observation']['result'], observed,
                            observed if d['reuse'] else None)
            totals[label] += 1
            totals['acquisitions'] += len(d['new'])
    # Integer units of 1/20. Same risk weights as the earlier study.
    totals['loss20'] = (200 * (totals['wrong'] + totals['rejection'])
                        + 20 * totals['unnecessary'] + totals['acquisitions'])
    return dict(totals)


def tune(dev):
    assert dev['split'] == 'dev' and dev['freeze_sha256'] == check_freeze()
    cases = list(units(dev))
    curves, chosen = {}, {}
    for method in ('nearest', 'boundary', 'random'):
        seeds = SEEDS if method == 'random' else SEEDS[:1]
        curves[method] = {str(k): [score_dev(cases, method, k, s) for s in seeds] for k in CAPS}
        chosen[method] = min(CAPS, key=lambda k: (sum(v['loss20'] for v in curves[method][str(k)]), k))
    return {'dev_sha256': sha(EV / 'dev-grid.json'), 'freeze_sha256': check_freeze(),
            'curves': curves, 'chosen': chosen}


def arms(chosen):
    yield 'raw', 'raw', 0, None
    yield 'retire', 'retire', 0, None
    yield 'nearest_1', 'nearest', 1, None
    yield 'boundary_1', 'boundary', 1, None
    yield 'random_4', 'random', 4, SEEDS[0]
    yield 'full', 'full', 6, None
    yield 'fixed', 'fixed', 6, None
    yield 'trace', 'trace', 6, None
    yield 'representative', 'representative', 1, None
    for method in ('nearest', 'boundary'):
        yield method, method, chosen[method], None
    for seed in SEEDS:
        yield 'random_' + str(seed), 'random', chosen['random'], seed


# Additional random seeds, original bank order and duplicated tuned settings
# can be evaluated offline without inventing extra physical executions.
HOST_ARMS = ('nearest_1', 'boundary_1', 'random_4', 'full', 'trace', 'representative',
             'nearest', 'boundary', 'random_271828')


def host_call(unit, arm, cases, auto, temporary):
    return run_host(temporary, family=unit['family'], procedure_id=unit['id'],
                    environment=unit['env'], document={'source': unit['proc']['source'],
                                                       'bank': unit['bank']},
                    validator='boundary-study-v1/' + arm, cases=cases, auto=auto)


def run_eval(grid, chosen):
    rows, controls, storage, shocks = [], [], [], []
    for unit in units(grid):
        if not unit['eligible']:
            continue
        for arm, method, cap, seed in arms(chosen):
            planned = list(decisions(unit, method, cap, seed))
            cases = [{'query': unit['proc']['queries'][i-6], 'probes': probes,
                      'first': unit['target'][i]['observation'], 'repeat': unit['repeat'][i]['observation']}
                     for i, d, probes in planned]
            actual = {}
            if arm in HOST_ARMS:
                for auto in (False, True):
                    with tempfile.TemporaryDirectory() as tmp:
                        host, snapshots, stats = host_call(unit, arm, cases, auto, Path(tmp) / 'paired')
                    assert len(cases) == len(host) == len(snapshots)
                    actual[auto] = host
                    storage.append({'unit': unit['id'], 'arm': arm, 'auto': auto, **stats})
                    if auto and arm in ('nearest_1', 'boundary'):
                        controls.extend(snapshots)
            for ordinal, (i, decision, _) in enumerate(planned):
                case = cases[ordinal]
                expected = unit['original'][i]['observation']['result']
                launch = decision['reuse']
                first = case['first'] if launch else None
                retired = launch and not first['accepted']
                repeated = case['repeat'] if launch else None
                protected = None if retired else repeated
                row = {'unit': unit['id'], 'index': i, 'arm': arm, **decision,
                       'first': outcome(expected, case['first'], first),
                       'repeat': outcome(expected, case['repeat'], repeated)}
                if actual:
                    row['auto'] = outcome(expected, case['repeat'], protected)
                    for feedback, host in actual.items():
                        value = host[ordinal]
                        assert value['first'] == first and value['repeat'] == (protected if feedback else repeated)
                        assert value['json_match'] and value['acquisitions'] == len(decision['new'])
                        assert value['retired'] == (feedback and retired)
                        assert value['final_retired'] == (feedback and (retired or
                            (repeated is not None and not repeated['accepted'])))
                        row['guarded' if feedback else 'plain'] = {
                            key: value[key] for key in ('receipt_sha256', 'reopened_sha256', 'retired')}
                rows.append(row)
            if arm == 'boundary':
                # One deliberately transient error per unit on its first correct reuse.
                # This is a separate, explicitly selected adverse scenario.
                for j, (i, d, _) in enumerate(planned):
                    case = cases[j]
                    expect = unit['original'][i]['observation']['result']
                    if d['reuse'] and all(matched(expect, case[k]) for k in ('first', 'repeat')):
                        altered = {**case, 'first': {'accepted': False, 'error': 'InjectedTransient'}}
                        for auto in (False, True):
                            with tempfile.TemporaryDirectory() as tmp:
                                result, _, _ = host_call(unit, arm, [altered], auto, Path(tmp) / 'paired')
                            assert result[0]['first'] == altered['first'] and result[0]['json_match']
                            assert result[0]['repeat'] == (None if auto else case['repeat'])
                            shocks.append({'unit': unit['id'], 'index': i, 'auto': auto,
                                           'recovered': result[0]['repeat'] is not None,
                                           'retired': result[0]['retired']})
                        break
    return rows, controls, storage, shocks


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    if sys.argv[1:] == ['tune']:
        if (EV / 'eval-grid.json').exists():
            raise ValueError('Evaluation grid already present')
        value = tune(read('dev-grid.json'))
        save('tuning.json', {**value, 'created': now()})
        print(value['chosen'])
    elif sys.argv[1:] == ['run']:
        grid, tuning = read('eval-grid.json'), read('tuning.json')
        assert grid['split'] == 'eval' and grid['freeze_sha256'] == check_freeze()
        assert sha(EV / 'tuning.json') == grid['tuning_sha256']
        assert tune(read('dev-grid.json')) == {k: v for k, v in tuning.items() if k != 'created'}
        rows, controls, storage, shocks = run_eval(grid, tuning['chosen'])
        assert check_freeze() == grid['freeze_sha256']
        save('controls-input.json', controls)
        save('results.json', {'rows': rows, 'storage': storage, 'transient': shocks,
                              'inputs': {n: sha(EV / n) for n in ('freeze.json', 'dev-grid.json',
                                  'tuning.json', 'eval-grid.json', 'controls-input.json')},
                              'created': now()})
        print(len(rows), 'policy decisions,', len(controls), 'control snapshots')
    else:
        raise SystemExit('experiment.py tune | run')


if __name__ == '__main__':
    main()
