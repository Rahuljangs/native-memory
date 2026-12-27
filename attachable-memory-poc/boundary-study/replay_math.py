"""Cross-platform audit of the frozen selector's binary64 log features.

The collection code still runs unchanged. Only offline verification uses this
context. There are no per-input overrides and no dependency on target outputs.
"""
from contextlib import contextmanager
from decimal import Decimal, localcontext
from functools import lru_cache
import math
from types import SimpleNamespace
from unittest.mock import patch

from collect import read
from experiment import arms, decisions, outcome, tune, units
import policy


@lru_cache(maxsize=1024)
def logarithm(value):
    # Compute ln(1 + x) before the single conversion to binary64. Inputs here
    # are nonnegative feature magnitudes from this finite fixture corpus.
    with localcontext() as ctx:
        ctx.prec = 100
        return float((1 + Decimal.from_float(float(value))).ln())


@contextmanager
def reference_features():
    # Keep the imported frozen functions and the platform math module intact.
    # Replace only the policy module's math reference in this offline process.
    with patch.object(policy, 'math', SimpleNamespace(copysign=math.copysign, log1p=logarithm)):
        yield


def platform_diagnostic():
    """Report native differences separately without relaxing evidence checks."""
    dev = read('dev-grid.json')
    evaluation = read('eval-grid.json')
    chosen = read('tuning.json')['chosen']
    stored = {(r['unit'], r['arm'], r['index']): r for r in read('results.json')['rows']}
    differing, outcomes, changed_units = 0, 0, set()
    for unit in units(evaluation):
        for arm, method, cap, seed in arms(chosen):
            for index, d, _ in decisions(unit, method, cap, seed):
                row = stored[unit['id'], arm, index]
                if any(row[k] != value for k, value in d.items()):
                    differing += 1
                    changed_units.add((unit['id'], arm))
                obs = unit['target'][index]['observation']
                gold = unit['original'][index]['observation']['result']
                outcomes += outcome(gold, obs, obs if d['reuse'] else None) != row['first']
    return {'native_caps': tune(dev)['chosen'], 'native_plan_or_cache_differences_at_saved_caps': differing,
            'native_first_outcome_differences_at_saved_caps': outcomes, 'affected': sorted(changed_units)}


if __name__ == '__main__':
    import json
    print(json.dumps(platform_diagnostic(), sort_keys=True))
