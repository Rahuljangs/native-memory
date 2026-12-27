import unittest

from selector import boundary_plan, nearest, plan, select
from attachable_memory.boundaries import signature


class SelectionTests(unittest.TestCase):
    def test_previous_fractional_miss_and_uncovered_fallback(self):
        bank = [-36.0, -0.5, 28]
        order = nearest(-40.5625, bank)
        self.assertEqual(order[0], 0)
        self.assertEqual(boundary_plan(-40.5625, bank, order, 1), ([1], False))
        self.assertEqual(boundary_plan('unset', bank, order, 1), (order, True))

    def test_nested_types_and_presence(self):
        for a, b in [({}, {'x': None}), (False, 0), ([0.25], [1.0]), ('1', 1),
                     ('-3.5', '-3.0'), ([''], [' ']), ('10.0', '1e-1')]:
            self.assertNotEqual(signature(a), signature(b))
        self.assertEqual(signature({'a': 2, 'b': [True]}), signature({'b': [True], 'a': 3.0}))

    def test_shared_failure_only_shortcuts_a_selected_probe(self):
        bank = [{'expected': 2}, {'expected': 5}]
        cache = {1: {'accepted': False}}
        def forbidden(_):
            self.fail('Unnecessary probe')
        self.assertEqual(select([0, 1], bank, cache, forbidden), ([1], [], False))
        self.assertEqual(select([0], bank, cache, lambda _: {'accepted': True, 'result': 2}),
                         ([0], [0], True))

    def test_ordinary_nearest_does_not_see_trace_results(self):
        bank = [{'input': {'x': 5}}, {'input': {}}, {'input': {'x': 0}}]
        args = ('nearest', 1, None, {'x': 6}, bank)
        self.assertEqual(plan(*args, [True]*3), plan(*args, [False]*3))
        self.assertEqual(plan('trace', 6, None, {}, bank, [False, False, True]), ([2], False))
