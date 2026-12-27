"""Authored pandas upgrade cases. Import constructs data; it executes no pandas.

All source, repair and oracle strings are frozen before target executions.
`private` is evaluator-only. Inputs are disjoint within each procedure.
"""
from copy import deepcopy
from textwrap import dedent


SOURCE = "https://pandas.pydata.org/pandas-docs/version/2.0/whatsnew/v2.0.0.html"


def _case(number, objective, source, repair, oracle, values, operation, schema, symbols, change, rationale):
    assert len(values) == 8
    return {"id": f"pandas-p{number:02d}", "library": "pandas", "objective": objective,
            "source": dedent(source).strip() + "\n", "repair_source": dedent(repair).strip() + "\n",
            "oracle_source": dedent(oracle).strip() + "\n",
            "inputs": {"build": deepcopy(values[:2]), "probes": deepcopy(values[2:6]),
                       "downstream": deepcopy(values[6:])},
            "public_features": {"operation_family": operation, "input_schema": schema,
                                "observed_api_symbols": symbols},
            "private": {"change_class": change, "source_url": SOURCE, "rationale": rationale}}


CASES = [
    _case(1, "Concatenate two nonempty integer sequences, preserving their order and duplicates.",
        '''
        import pandas as pd
        def solve(x):
            left = pd.Series(x["left"], dtype="int64")
            right = pd.Series(x["right"], dtype="int64")
            return left.append(right, ignore_index=True).tolist()
        ''',
        '''
        import pandas as pd
        def solve(x):
            parts = [pd.Series(x[name], dtype="int64") for name in ("left", "right")]
            return pd.concat(parts, ignore_index=True).tolist()
        ''',
        '''
        def solve(x):
            return list(x["left"]) + list(x["right"])
        ''',
        [{"left": [a, a + 2], "right": [b, b]} for a, b in
         [(2, 9), (-4, 7), (13, 5), (-15, 22), (31, -6), (44, 8), (-29, 53), (67, -11)]],
        "sequence_combination", {"left": "nonempty list[int]", "right": "nonempty list[int]"},
        ["pandas.Series", "pandas.Series.append"], "removed_api", "Series.append was removed; concat preserves the objective."),

    _case(2, "Return index/value pairs in the supplied order, preserving each string index and integer value.",
        '''
        import pandas as pd
        def solve(x):
            series = pd.Series(x["values"], index=x["labels"], dtype="int64")
            return [[key, int(value)] for key, value in series.iteritems()]
        ''',
        '''
        import pandas as pd
        def solve(x):
            series = pd.Series(x["values"], index=x["labels"], dtype="int64")
            return [[key, int(value)] for key, value in series.items()]
        ''',
        '''
        def solve(x):
            return [[key, value] for key, value in zip(x["labels"], x["values"])]
        ''',
        [{"labels": ["west" + str(a), "east" + str(b)], "values": [a, b]} for a, b in
         [(3, 8), (-5, 12), (16, 4), (27, -3), (-19, 41), (62, 7), (84, -26), (95, 33)]],
        "indexed_iteration", {"labels": "list[str]", "values": "same-length list[int]"},
        ["pandas.Series", "pandas.Series.iteritems"], "removed_api", "Series.iteritems was removed in favor of items."),

    _case(3, "Serialize integer rows in columns a,b as comma-separated text without header/index and with '|' after each row.",
        '''
        import pandas as pd
        def solve(x):
            return pd.DataFrame(x["rows"], columns=["a", "b"]).to_csv(
                index=False, header=False, line_terminator="|")
        ''',
        '''
        import pandas as pd
        def solve(x):
            return pd.DataFrame(x["rows"], columns=["a", "b"]).to_csv(
                index=False, header=False, lineterminator="|")
        ''',
        '''
        import csv
        import io
        def solve(x):
            stream = io.StringIO(newline="")
            writer = csv.writer(stream, lineterminator="|")
            writer.writerows([[row["a"], row["b"]] for row in x["rows"]])
            return stream.getvalue()
        ''',
        [{"rows": [{"a": a, "b": b}, {"a": b + 1, "b": a - 1}]} for a, b in
         [(1, 4), (7, -2), (14, 9), (-21, 16), (35, 28), (46, -13), (58, 72), (-81, 64)]],
        "tabular_serialization", {"rows": "nonempty list[{a:int,b:int}]"},
        ["pandas.DataFrame", "pandas.DataFrame.to_csv"], "removed_argument", "The line_terminator argument was removed; lineterminator is the replacement."),

    _case(4, "Sum integer amounts by string group; output group names as unchanged strings.",
        '''
        import pandas as pd
        def solve(x):
            frame = pd.DataFrame(x["rows"])
            return {str(key): int(group["amount"].sum()) for key, group in frame.groupby(["group"], sort=True)}
        ''',
        '''
        import pandas as pd
        def solve(x):
            frame = pd.DataFrame(x["rows"])
            return {str(key): int(group["amount"].sum()) for key, group in frame.groupby("group", sort=True)}
        ''',
        '''
        def solve(x):
            totals = {}
            for row in x["rows"]:
                totals[row["group"]] = totals.get(row["group"], 0) + row["amount"]
            return totals
        ''',
        [{"rows": [{"group": "A" + str(a), "amount": a}, {"group": "B" + str(b), "amount": b},
                   {"group": "A" + str(a), "amount": b - a}]} for a, b in
         [(2, 6), (-3, 11), (15, 7), (24, -8), (-17, 39), (43, 29), (57, -22), (68, 91)]],
        "grouped_aggregation", {"rows": "nonempty list[{group:str,amount:int}]"},
        ["pandas.DataFrame", "pandas.DataFrame.groupby", "pandas.Series.sum"], "behavior_change",
        "Iterating groupby with a one-element column list now yields tuple keys rather than scalar keys."),

    _case(5, "Parse each date independently as ISO YYYY-MM-DD or English abbreviated-month DD, YYYY; return ISO dates in order.",
        '''
        import pandas as pd
        def solve(x):
            return pd.to_datetime(x["dates"]).strftime("%Y-%m-%d").tolist()
        ''',
        '''
        import pandas as pd
        def solve(x):
            return [pd.Timestamp(value).strftime("%Y-%m-%d") for value in x["dates"]]
        ''',
        '''
        from datetime import datetime
        def solve(x):
            result = []
            for value in x["dates"]:
                pattern = "%Y-%m-%d" if value[:4].isdigit() else "%b %d, %Y"
                result.append(datetime.strptime(value, pattern).strftime("%Y-%m-%d"))
            return result
        ''',
        [{"dates": values} for values in [
            ["2018-01-02", "2018-01-13"], ["2019-02-04", "2019-02-19"],
            ["2020-03-06", "2020-03-21"], ["Apr 08, 2021", "Apr 23, 2021"],
            ["2022-05-10", "May 25, 2022"], ["Jun 12, 2023", "2023-06-27"],
            ["2024-07-14", "Jul 29, 2024"], ["Aug 16, 2025", "2025-08-31"]]],
        "date_normalization", {"dates": "nonempty list[str], valid dates in either declared format"},
        ["pandas.to_datetime", "pandas.DatetimeIndex.strftime"], "behavior_change",
        "Vector datetime parsing now chooses a consistent format from the first nonmissing value; elementwise parsing preserves this task objective."),

    _case(6, "Return arithmetic means for integer columns a,b, ignoring an optional nonnumeric label column.",
        '''
        import pandas as pd
        def solve(x):
            return {key: float(value) for key, value in pd.DataFrame(x["rows"]).mean().items()}
        ''',
        '''
        import pandas as pd
        def solve(x):
            return {key: float(value) for key, value in pd.DataFrame(x["rows"]).mean(numeric_only=True).items()}
        ''',
        '''
        def solve(x):
            return {key: sum(row[key] for row in x["rows"]) / len(x["rows"]) for key in ("a", "b")}
        ''',
        [{"rows": [{"a": a, "b": b, **({"label": "first"} if labels else {})},
                   {"a": a + 4, "b": b - 2, **({"label": "second"} if labels else {})}]}
         for a, b, labels in [(2, 8, False), (11, -3, False), (24, 17, False), (36, -9, False),
                              (-15, 42, True), (53, 26, True), (67, -31, True), (89, 74, True)]],
        "column_aggregation", {"rows": "nonempty list[{a:int,b:int,label?:str}]"},
        ["pandas.DataFrame", "pandas.DataFrame.mean"], "behavior_change",
        "DataFrame reductions changed numeric_only from the previous default to False; explicit numeric selection preserves the task."),

    _case(7, "Sum the explicitly selected integer amount column by string group.",
        '''
        import pandas as pd
        def solve(x):
            grouped = pd.DataFrame(x["rows"]).groupby("group")["amount"].sum()
            return {str(key): int(value) for key, value in grouped.items()}
        ''',
        '''
        import pandas as pd
        def solve(x):
            frame = pd.DataFrame(x["rows"])
            groups = frame.groupby("group", sort=True)
            return {str(name): int(part["amount"].sum()) for name, part in groups}
        ''',
        '''
        def solve(x):
            totals = {}
            for row in x["rows"]:
                totals[row["group"]] = totals.get(row["group"], 0) + row["amount"]
            return totals
        ''',
        [{"rows": [{"group": "oak", "amount": a}, {"group": "pine", "amount": b},
                   {"group": "oak", "amount": a + b}]} for a, b in
         [(4, 10), (-7, 14), (18, 25), (32, -6), (-23, 45), (56, 39), (71, -48), (83, 97)]],
        "grouped_aggregation", {"rows": "nonempty list[{group:str,amount:int}]"},
        ["pandas.DataFrame", "pandas.DataFrame.groupby", "pandas.core.groupby.generic.SeriesGroupBy.sum"],
        "stable_control", "Explicit scalar grouping and numeric-column selection avoid the tested default/key-shape transitions."),

    _case(8, "Treat null entries as zero and return the integer total of the sequence.",
        '''
        import pandas as pd
        def solve(x):
            return int(pd.Series(x["values"], dtype="float64").fillna(0).sum())
        ''',
        '''
        import pandas as pd
        def solve(x):
            values = pd.Series([0 if v is None else v for v in x["values"]], dtype="int64")
            return int(values.sum())
        ''',
        '''
        def solve(x):
            return sum(0 if value is None else value for value in x["values"])
        ''',
        [{"values": [a, None, b, a - b]} for a, b in
         [(3, 9), (12, -4), (23, 16), (-34, 27), (45, -18), (61, 37), (-72, 49), (86, 55)]],
        "missing_value_aggregation", {"values": "nonempty list[int|null], integer magnitudes below 1000"},
        ["pandas.Series", "pandas.Series.fillna", "pandas.Series.sum"], "stable_control",
        "Explicit float representation and zero filling are unchanged for these bounded values."),

    _case(9, "Sort rows by ascending integer rank, preserving original order for ties; return their string labels.",
        '''
        import pandas as pd
        def solve(x):
            frame = pd.DataFrame(x["rows"])
            return frame.sort_values("rank", kind="mergesort")["label"].tolist()
        ''',
        '''
        import pandas as pd
        def solve(x):
            frame = pd.DataFrame(x["rows"])
            frame["position"] = list(range(len(frame)))
            return frame.sort_values(["rank", "position"])["label"].tolist()
        ''',
        '''
        def solve(x):
            return [row["label"] for row in sorted(x["rows"], key=lambda row: row["rank"])]
        ''',
        [{"rows": [{"label": "alpha" + str(a), "rank": b}, {"label": "beta" + str(b), "rank": a},
                   {"label": "gamma" + str(a), "rank": b}]} for a, b in
         [(1, 5), (8, -2), (-14, 19), (26, 12), (38, -7), (-43, 57), (69, 31), (-82, 94)]],
        "tabular_ordering", {"rows": "nonempty list[{rank:int,label:str}]"},
        ["pandas.DataFrame", "pandas.DataFrame.sort_values"], "stable_control",
        "The task specifies a stable sort explicitly, independent of default sorting choices."),

    _case(10, "Return integer values strictly above the supplied threshold, in original order.",
        '''
        import pandas as pd
        def solve(x):
            frame = pd.DataFrame({"value": x["values"]})
            return frame.loc[frame["value"] > x["threshold"], "value"].tolist()
        ''',
        '''
        import pandas as pd
        def solve(x):
            values = pd.Series(x["values"], dtype="int64")
            return values[values.gt(x["threshold"])].tolist()
        ''',
        '''
        def solve(x):
            return [value for value in x["values"] if value > x["threshold"]]
        ''',
        [{"values": [a - 5, b, a, b - 3], "threshold": a} for a, b in
         [(2, 9), (-6, 3), (17, 26), (28, 19), (-35, -21), (46, 62), (73, 58), (-84, -69)]],
        "tabular_filtering", {"values": "nonempty list[int]", "threshold": "int"},
        ["pandas.DataFrame", "pandas.DataFrame.loc"], "stable_control",
        "Explicit boolean filtering has the same objective across the selected releases."),
]
