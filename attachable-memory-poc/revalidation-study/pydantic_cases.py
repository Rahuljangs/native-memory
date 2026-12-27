"""Authored Pydantic upgrade fixtures; importing runs no library code.

Every case has a fixed task objective and two build/four probe/two downstream
inputs. Migration-derived categories belong to evaluator-only private metadata.
"""
from copy import deepcopy
from textwrap import dedent


SOURCE = "https://docs.pydantic.dev/2.10/migration/"


def _case(number, objective, source, repair, oracle, values, operation, schema, symbols, change, rationale):
    assert len(values) == 8
    return {"id": f"pydantic-p{number:02d}", "library": "pydantic", "objective": objective,
            "source": dedent(source).strip() + "\n", "repair_source": dedent(repair).strip() + "\n",
            "oracle_source": dedent(oracle).strip() + "\n",
            "inputs": {"build": deepcopy(values[:2]), "probes": deepcopy(values[2:6]),
                       "downstream": deepcopy(values[6:])},
            "public_features": {"operation_family": operation, "input_schema": schema,
                                "observed_api_symbols": symbols},
            "private": {"change_class": change, "source_url": SOURCE, "rationale": rationale}}


CASES = [
    _case(1, "Normalize integer values and ASCII integer strings to int; preserve other strings. Return value and its Python type name.",
        '''
        from typing import Union
        from pydantic import BaseModel
        class Record(BaseModel):
            value: Union[int, str]
        def solve(x):
            value = Record(**x).value
            return {"value": value, "kind": type(value).__name__}
        ''',
        '''
        import re
        from typing import Union
        from pydantic import BaseModel
        class Record(BaseModel):
            value: Union[int, str]
        def solve(x):
            raw = x["value"]
            normalized = int(raw) if isinstance(raw, str) and re.fullmatch(r"[+-]?[0-9]+", raw) else raw
            value = Record(value=normalized).value
            return {"value": value, "kind": type(value).__name__}
        ''',
        '''
        def solve(x):
            raw = x["value"]
            try:
                value = int(raw)
            except ValueError:
                value = raw
            return {"value": value, "kind": type(value).__name__}
        ''',
        [{"value": value} for value in [7, -12, 24, "plum", "38", "-49", "0061", "+73"]],
        "scalar_normalization", {"value": "int or ASCII integer string or alphabetic string"},
        ["pydantic.BaseModel"], "behavior_change", "V2 preserves an already matching string union branch instead of V1 left-to-right coercion."),

    _case(2, "Convert the finite numeric value to an integer by truncating toward zero.",
        '''
        from pydantic import BaseModel
        class Record(BaseModel):
            value: int
        def solve(x):
            return Record(**x).value
        ''',
        '''
        from pydantic import BaseModel
        class Record(BaseModel):
            value: int
        def solve(x):
            return Record(value=int(x["value"])).value
        ''',
        '''
        import math
        def solve(x):
            return math.trunc(x["value"])
        ''',
        [{"value": value} for value in [8.0, -13.0, 25, -36.0, 47.75, -58.25, 69.875, -81.125]],
        "scalar_normalization", {"value": "finite int or float, magnitude below 1000"},
        ["pydantic.BaseModel"], "behavior_change", "V1 truncates fractional floats for int fields; V2 only accepts floats with a zero fractional part."),

    _case(3, "Convert a string or finite numeric value to its ordinary Python string representation.",
        '''
        from pydantic import BaseModel
        class Record(BaseModel):
            value: str
        def solve(x):
            return Record(**x).value
        ''',
        '''
        from pydantic import BaseModel
        class Record(BaseModel):
            value: str
        def solve(x):
            return Record(value=str(x["value"])).value
        ''',
        '''
        def solve(x):
            return str(x["value"])
        ''',
        [{"value": value} for value in ["cedar", "birch", "willow", "maple", 47, -58.5, 69.25, -83]],
        "scalar_normalization", {"value": "str or finite int or float; no bool"},
        ["pydantic.BaseModel"], "behavior_change", "Coercing numbers to strings is no longer enabled by default in V2."),

    _case(4, "Preserve a name and optional integer value; if the value is omitted, return null for it.",
        '''
        from typing import Optional
        from pydantic import BaseModel
        class Record(BaseModel):
            name: str
            value: Optional[int]
        def solve(x):
            record = Record(**x)
            return {"name": record.name, "value": record.value}
        ''',
        '''
        from typing import Optional
        from pydantic import BaseModel
        class Record(BaseModel):
            name: str
            value: Optional[int] = None
        def solve(x):
            record = Record(**x)
            return {"name": record.name, "value": record.value}
        ''',
        '''
        def solve(x):
            return {"name": x["name"], "value": x.get("value")}
        ''',
        [{"name": "amber", "value": 4}, {"name": "bronze", "value": -9},
         {"name": "coral", "value": None}, {"name": "denim", "value": 27},
         {"name": "emerald"}, {"name": "fawn"}, {"name": "garnet"}, {"name": "hazel"}],
        "record_defaults", {"name": "str", "value": "optional int|null"},
        ["pydantic.BaseModel"], "behavior_change", "Optional without a default supplies None in V1 but is required in V2; explicit None restores the objective."),

    _case(5, "Export every supplied public field of a record: code, and score when present.",
        '''
        from pydantic import BaseModel
        class Basic(BaseModel):
            code: str
        class Scored(Basic):
            score: int
        class Envelope(BaseModel):
            item: Basic
        def solve(x):
            item = Scored(**x) if "score" in x else Basic(**x)
            return Envelope(item=item).dict()["item"]
        ''',
        '''
        from pydantic import BaseModel
        class Basic(BaseModel):
            code: str
        class Scored(Basic):
            score: int
        class Envelope(BaseModel):
            item: Basic
        def solve(x):
            item = Scored(**x) if "score" in x else Basic(**x)
            return Envelope(item=item).item.dict()
        ''',
        '''
        def solve(x):
            result = {"code": x["code"]}
            if "score" in x:
                result["score"] = x["score"]
            return result
        ''',
        [{"code": "atlas"}, {"code": "boreal"}, {"code": "cinder"}, {"code": "delta"},
         {"code": "ember", "score": 17}, {"code": "fjord", "score": -28},
         {"code": "grove", "score": 39}, {"code": "harbor", "score": -51}],
        "nested_serialization", {"code": "str", "score": "optional int"},
        ["pydantic.BaseModel", "pydantic.BaseModel.dict"], "behavior_change",
        "V2 nested serialization includes fields of the annotated base type; V1 includes subclass fields. These deliberately public toy fields are all required by the objective."),

    _case(6, "Parse the supplied JSON text containing an integer array and return that array.",
        '''
        from typing import List
        from pydantic import parse_raw_as
        def solve(x):
            return parse_raw_as(List[int], x["json_text"])
        ''',
        '''
        import json
        from typing import List
        from pydantic import parse_obj_as
        def solve(x):
            return parse_obj_as(List[int], json.loads(x["json_text"]))
        ''',
        '''
        import json
        def solve(x):
            values = json.loads(x["json_text"])
            if not isinstance(values, list) or not all(type(value) is int for value in values):
                raise ValueError("Expected a JSON integer array")
            return values
        ''',
        [{"json_text": value} for value in ["[2, 5]", "[-8, 11]", "[14, 17, 20]", "[-23, 26, 29]",
            "[32, -35, 38, 41]", "[-44, 47]", "[50, 53, -56]", "[-59, 62, 65, 68]"]],
        "json_validation", {"json_text": "valid JSON nonempty array of integers"},
        ["pydantic.parse_raw_as"], "removed_api", "parse_raw_as is removed in V2; separate JSON decoding and object validation preserve the task."),

    _case(7, "Validate a positive integer quantity below 1000 and return twice that quantity.",
        '''
        from pydantic import BaseModel, Field
        class Record(BaseModel):
            quantity: int = Field(gt=0, lt=1000)
        def solve(x):
            return Record(**x).quantity * 2
        ''',
        '''
        from pydantic import BaseModel, Field
        class Record(BaseModel):
            quantity: int = Field(gt=0, lt=1000)
        def solve(x):
            record = Record(quantity=x["quantity"])
            return record.quantity + record.quantity
        ''',
        '''
        def solve(x):
            quantity = x["quantity"]
            if type(quantity) is not int or not 0 < quantity < 1000:
                raise ValueError("Quantity out of range")
            return 2 * quantity
        ''',
        [{"quantity": value} for value in [3, 9, 18, 37, 64, 125, 246, 511]],
        "bounded_numeric_validation", {"quantity": "int in [1,999]"},
        ["pydantic.BaseModel", "pydantic.Field"], "stable_control",
        "Explicit numeric bounds and already-integer inputs do not depend on the changed coercion behavior."),

    _case(8, "Validate a named nested location and return name, city and postal code in that order.",
        '''
        from pydantic import BaseModel
        class Location(BaseModel):
            city: str
            postal: str
        class Record(BaseModel):
            name: str
            location: Location
        def solve(x):
            record = Record(**x)
            return [record.name, record.location.city, record.location.postal]
        ''',
        '''
        from pydantic import BaseModel
        class Location(BaseModel):
            city: str
            postal: str
        class Record(BaseModel):
            name: str
            location: Location
        def solve(x):
            place = Location(**x["location"])
            record = Record(name=x["name"], location=place)
            return [record.name, place.city, place.postal]
        ''',
        '''
        def solve(x):
            return [x["name"], x["location"]["city"], x["location"]["postal"]]
        ''',
        [{"name": name, "location": {"city": city, "postal": postal}} for name, city, postal in
         [("Asha", "Pune", "411001"), ("Bran", "York", "YO10"), ("Cleo", "Lima", "15001"),
          ("Dara", "Oslo", "0150"), ("Evan", "Kochi", "682001"), ("Faye", "Bern", "3001"),
          ("Gita", "Sendai", "980-0001"), ("Hugo", "Leeds", "LS1")]],
        "nested_validation", {"name": "str", "location": "{city:str,postal:str}"},
        ["pydantic.BaseModel"], "stable_control", "Explicitly typed nested objects with string inputs preserve ordinary validation behavior."),

    _case(9, "Validate a color and positive intensity, then return the corresponding red/green/blue channel vector.",
        '''
        from typing import Literal
        from pydantic import BaseModel, Field
        class Record(BaseModel):
            color: Literal["red", "green", "blue"]
            intensity: int = Field(gt=0, le=255)
        def solve(x):
            record = Record(**x)
            channels = {"red": 0, "green": 1, "blue": 2}
            result = [0, 0, 0]
            result[channels[record.color]] = record.intensity
            return result
        ''',
        '''
        from typing import Literal
        from pydantic import BaseModel, Field
        class Record(BaseModel):
            color: Literal["red", "green", "blue"]
            intensity: int = Field(gt=0, le=255)
        def solve(x):
            record = Record(**x)
            return [record.intensity if record.color == name else 0 for name in ("red", "green", "blue")]
        ''',
        '''
        def solve(x):
            return [x["intensity"] if x["color"] == color else 0 for color in ("red", "green", "blue")]
        ''',
        [{"color": color, "intensity": value} for color, value in
         [("red", 5), ("green", 13), ("blue", 29), ("red", 47), ("green", 83), ("blue", 127), ("red", 181), ("green", 239)]],
        "enumeration_validation", {"color": "red|green|blue", "intensity": "int in [1,255]"},
        ["pydantic.BaseModel", "pydantic.Field"], "stable_control",
        "Literal membership and explicit integer range checks avoid changing implicit conversion rules."),

    _case(10, "Parse an exact finite decimal string and format it to two decimal places using half-up rounding.",
        '''
        from decimal import Decimal, ROUND_HALF_UP
        from pydantic import BaseModel
        class Record(BaseModel):
            value: Decimal
        def solve(x):
            value = Record(**x).value
            return format(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP), "f")
        ''',
        '''
        from decimal import Decimal, ROUND_HALF_UP
        from pydantic import BaseModel
        class Record(BaseModel):
            value: Decimal
        def solve(x):
            parsed = Decimal(x["value"])
            value = Record(value=parsed).value
            return str(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        ''',
        '''
        from decimal import Decimal, ROUND_HALF_UP
        def solve(x):
            cents = (Decimal(x["value"]) * 100).to_integral_value(rounding=ROUND_HALF_UP)
            sign = "-" if cents < 0 else ""
            whole, fraction = divmod(abs(int(cents)), 100)
            return sign + str(whole) + "." + str(fraction).zfill(2)
        ''',
        [{"value": value} for value in ["12.345", "-23.456", "34.567", "-45.675", "56.785", "-67.895", "78.995", "-89.005"]],
        "decimal_validation", {"value": "finite decimal string; absolute value between 1 and 1000"},
        ["pydantic.BaseModel"], "stable_control",
        "Exact Decimal input and explicit rounding avoid binary-float conversion and unchanged-signature assumptions."),
]
