"""Ten authored NumPy procedures; no NumPy import or case execution here."""
import textwrap


def code(body):
    return textwrap.dedent(body).strip() + "\n"


def case(identifier, objective, source, repair, oracle, pairs, symbols, change, family, schema):
    return {"id": identifier, "library": "numpy", "objective": objective,
            "source": code(source), "repair_source": code(repair), "oracle_source": code(oracle),
            "inputs": {"build": pairs[:2], "probes": pairs[2:6], "downstream": pairs[6:]},
            "public_features": {"operation_family": family, "input_schema": schema,
                                "observed_api_symbols": symbols},
            "private": {"change_class": change,
                "source_url": "https://numpy.org/doc/2.0/numpy_2_0_migration_guide.html",
                "rationale": "Directed real-upgrade fixture authored from migration documentation; not a randomly sampled program."}}


def ab(values):
    return [{"a": a, "b": b} for a, b in values]


CASES = [
    case("numpy_int8_add", "Return the exact integer sum a+b; a fits int8 and all values/sums fit int64.",
         """
         import numpy as np
         def solve(x):
             return int(np.int8(x['a']) + x['b'])
         """, """
         import numpy as np
         def solve(x):
             return int(np.int64(x['a']) + np.int64(x['b']))
         """, "def solve(x):\n    return x['a'] + x['b']\n",
         ab([(12,7),(-20,5),(31,42),(110,30),(-110,-30),(6,130),(112,27),(-119,-21)]),
         ["numpy.int8", "numpy.int64"], "semantic", "integer_scalar_addition", {"a":"integer", "b":"integer"}),
    case("numpy_uint8_multiply", "Return exact integer a*b; a fits uint8 and operands/product fit int64.",
         """
         import numpy as np
         def solve(x):
             return int(np.uint8(x['a']) * x['b'])
         """, """
         import numpy as np
         def solve(x):
             return int(np.int64(x['a']) * np.int64(x['b']))
         """, "def solve(x):\n    return x['a'] * x['b']\n",
         ab([(4,5),(7,9),(2,3),(16,20),(2,256),(200,2),(17,18),(210,3)]),
         ["numpy.uint8", "numpy.int64"], "semantic", "integer_scalar_multiplication", {"a":"integer", "b":"integer"}),
    case("numpy_int16_subtract", "Return exact integer a-b; a fits int16 and operands/result fit int64.",
         """
         import numpy as np
         def solve(x):
             return int(np.int16(x['a']) - x['b'])
         """, """
         import numpy as np
         def solve(x):
             return int(np.int64(x['a']) - np.int64(x['b']))
         """, "def solve(x):\n    return x['a'] - x['b']\n",
         ab([(20,4),(-30,7),(100,20),(-32760,20),(30000,-4000),(0,40000),(-32000,1000),(32000,-900)]),
         ["numpy.int16", "numpy.int64"], "semantic", "integer_scalar_subtraction", {"a":"integer", "b":"integer"}),
    case("numpy_float32_add", "Return Python binary64 a+b; supplied a values are exactly representable in float32.",
         """
         import numpy as np
         def solve(x):
             return float(np.float32(x['a']) + x['b'])
         """, """
         import numpy as np
         def solve(x):
             return float(np.float64(x['a']) + np.float64(x['b']))
         """, "def solve(x):\n    return float(x['a']) + float(x['b'])\n",
         ab([(1.0,0.5),(2.0,0.25),(4.0,0.5),(1.0,2**-25),(8.0,2**-22),(2.0,1e40),(16.0,2**-21),(32.0,2**-20)]),
         ["numpy.float32", "numpy.float64"], "semantic", "floating_scalar_addition", {"a":"number", "b":"number"}),
    case("numpy_scalar_repr", "Return the base-10 text of an integer without a library type wrapper.",
         """
         import numpy as np
         def solve(x):
             return repr(np.int64(x['value']))
         """, """
         import numpy as np
         def solve(x):
             return str(int(np.int64(x['value'])))
         """, "def solve(x):\n    return str(x['value'])\n",
         [{"value":v} for v in [3,-8,0,126,-32769,1234567,9042,-70003]],
         ["numpy.int64"], "semantic", "scalar_representation", {"value":"integer"}),
    case("numpy_float_alias", "Convert the supplied numeric value/string to a Python binary64 float.",
         """
         import numpy as np
         def solve(x):
             return float(np.float_(x['value']))
         """, """
         import numpy as np
         def solve(x):
             return float(np.float64(x['value']))
         """, "def solve(x):\n    return float(x['value'])\n",
         [{"value":v} for v in [3,2.5,"4.25",-7,"0.125",1024.0,"12.875",-19.5]],
         ["numpy.float_"], "removed_api", "scalar_float_conversion", {"value":"number or numeric string"}),
    case("numpy_product_alias", "Return the integer product of a list; the empty product is one; result fits int64.",
         """
         import numpy as np
         def solve(x):
             return int(np.product(np.array(x['values'], dtype=np.int64)))
         """, """
         import numpy as np
         def solve(x):
             return int(np.prod(np.array(x['values'], dtype=np.int64)))
         """, "import math\ndef solve(x):\n    return math.prod(x['values'])\n",
         [{"values":v} for v in [[2,3],[4,5],[],[-2,3],[0,9],[2,3,4],[7,8,2],[-3,-4,5]]],
         ["numpy.product", "numpy.array"], "removed_api", "array_product", {"values":"integer list"}),
    case("numpy_explicit_sum", "Return exact sum of integer list, with all sums representable in int64.",
         """
         import numpy as np
         def solve(x):
             return int(np.sum(np.array(x['values'], dtype=np.int64), dtype=np.int64))
         """, """
         import numpy as np
         def solve(x):
             return int(np.sum(np.array(x['values'], dtype=np.int64), dtype=np.int64))
         """, "def solve(x):\n    return sum(x['values'])\n",
         [{"values":v} for v in [[1,2],[3,4],[],[-5,7],[120,40],[30000,6000],[17,31,42],[-112,-19,3]]],
         ["numpy.sum", "numpy.array"], "unchanged", "array_sum", {"values":"integer list"}),
    case("numpy_sort", "Return the supplied integer list sorted ascending, retaining duplicates.",
         """
         import numpy as np
         def solve(x):
             return np.sort(np.array(x['values'], dtype=np.int64)).tolist()
         """, """
         import numpy as np
         def solve(x):
             return np.sort(np.array(x['values'], dtype=np.int64)).tolist()
         """, "def solve(x):\n    return sorted(x['values'])\n",
         [{"values":v} for v in [[2,1],[5,3,4],[],[9,9,1],[-6,4,-3],[10000,-10000],[8,2,7,2],[-19,0,31,-8]]],
         ["numpy.sort", "numpy.array"], "unchanged", "array_sort", {"values":"integer list"}),
    case("numpy_clip", "Clamp every integer to inclusive lower/upper bounds (lower<=upper).",
         """
         import numpy as np
         def solve(x):
             return np.clip(np.array(x['values'], dtype=np.int64), x['lower'], x['upper']).tolist()
         """, """
         import numpy as np
         def solve(x):
             return np.clip(np.array(x['values'], dtype=np.int64), x['lower'], x['upper']).tolist()
         """, "def solve(x):\n    return [max(x['lower'], min(x['upper'], v)) for v in x['values']]\n",
         [{"values":v,"lower":lo,"upper":hi} for v,lo,hi in [([1,2],0,3),([-4,8],-2,5),([],0,1),([1,1],1,1),([-99,99],-5,5),([0,127,128],0,127),([-10,12,7],-3,9),([44,-31,8],-12,20)]],
         ["numpy.clip", "numpy.array"], "unchanged", "array_clip", {"values":"integer list", "lower":"integer", "upper":"integer"}),
]

CASES[4]["private"]["source_url"] = "https://numpy.org/neps/nep-0051-scalar-representation.html"
