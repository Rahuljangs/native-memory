"""An ulp in a feature can reverse a distance rank in the representative arm."""
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from collect import read
from experiment import decisions, units
from replay_math import reference_features, logarithm
import policy


class ReplayPrecision(unittest.TestCase):
    def test_perturbed_native_logarithm_and_restoration(self):
        unit = next(u for u in units(read('eval-grid.json')) if
                    u['id'] == 'marshmallow/3.19.0/3.26.1/event-duration')

        def representative():
            return next(decisions(unit, 'representative', 1, None))[1]['plan']

        def adjacent(x):
            return math.nextafter(logarithm(x), -math.inf) if x == 2 else logarithm(x)

        nearby = SimpleNamespace(copysign=math.copysign, log1p=adjacent)
        with patch.object(policy, 'math', nearby):
            changed = representative()
            with reference_features():
                canonical = representative()
            self.assertIs(policy.math, nearby)
            self.assertNotEqual(changed, canonical)
            self.assertEqual(representative(), changed)
