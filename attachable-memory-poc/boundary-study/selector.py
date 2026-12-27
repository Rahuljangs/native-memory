"""Policy planning sees old evidence, source file fingerprints and query inputs."""
import random
import sys

from collect import POC
sys.path[:0] = [str(POC / 'src'), str(POC / 'revalidation-study')]
from attachable_memory.boundaries import boundary_plan
from attachable_memory.revalidation import canonical, digest
from policy import features, order, RANDOM_SEED

CAPS = (1, 2, 4, 6)
SEEDS = (RANDOM_SEED, 101, 211, 307, 401)


def nearest(query, inputs):
    if len(inputs) == 6:
        return order(query, inputs, 'nearest')
    # Same frozen metric, extended only for banks shortened by old rejections.
    vectors = [features(x) for x in [query, *inputs]]
    keys = sorted(set().union(*(v.keys() for v in vectors)))
    scales = {k: max(1.0, *(abs(v.get(k, 0)) for v in vectors)) for k in keys}

    def distance(i):
        diff = sum(abs(vectors[i+1].get(k, 0) - vectors[0].get(k, 0))/scales[k] for k in keys)
        return diff, digest(inputs[i])
    return sorted(range(len(inputs)), key=distance)


def plan(method, cap, seed, query, bank, affected):
    inputs = [b['input'] for b in bank]
    ranked = nearest(query, inputs)
    fallback = False
    if method == 'boundary':
        selected, fallback = boundary_plan(query, inputs, ranked, cap)
    elif method == 'nearest':
        selected = ranked[:cap]
    elif method == 'full':
        selected = ranked
    elif method == 'fixed':
        selected = list(range(len(bank)))
    elif method == 'representative':
        # Medoid by sum of rank positions for each bank member as query.
        ranks = [nearest(x, inputs) for x in inputs]
        selected = [min(ranked, key=lambda i: (sum(r.index(i) for r in ranks), digest(inputs[i])))]
    elif method == 'trace':
        # Missing coverage is unknown and therefore affected.
        selected = [i for i in ranked if affected[i]] or ranked[:1]
    elif method == 'random':
        selected = list(range(len(inputs)))
        random.Random(seed).shuffle(selected)
        selected = selected[:cap]
    else:
        raise ValueError(method)
    return selected, fallback


def matched(expected, obs):
    return obs['accepted'] and canonical(expected) == canonical(obs['result'])


def select(plan_indices, bank, cache, observe):
    """A cached mismatch suffices to reject any conjunction, also for subsets."""
    known = [i for i in plan_indices if i in cache]
    failed = [i for i in known if not matched(bank[i]['expected'], cache[i])]
    consumed, acquired = [], []
    for i in (failed[:1] or plan_indices):
        if i not in cache:
            cache[i] = observe(i)
            acquired.append(i)
        consumed.append(i)
        if not matched(bank[i]['expected'], cache[i]):
            break
    return consumed, acquired, not failed and all(matched(bank[i]['expected'], cache[i]) for i in consumed)
