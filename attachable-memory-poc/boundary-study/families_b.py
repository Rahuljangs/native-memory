"""Authored API workloads based on upstream test idioms. See FAMILIES_B.md."""
from textwrap import dedent, indent


def case(name, body, values):
    """The first six inputs form the bank. Return standalone, inspectable source."""
    assert len(values) == 10
    return {
        "name": name,
        "source": "def run(x):\n" + indent(dedent(body).strip(), "    ") + "\n",
        "bank": values[:6],
        "queries": values[6:],
    }


def rows(keys, *values):
    return [dict(zip(keys.split(), args, strict=True)) for args in values]


CLICK = [
    case("command-name", """
        import click
        def dispatch():
            pass
        dispatch.__name__ = x
        return click.command()(dispatch).name
    """, ["build", "export_cmd", "refresh_group", "archive_jobs", "clean_grp",
          "rename_command", "ship_now", "index_command", "unpack_cmd", "summary"]),
    case("choice-help", """
        import click
        option = click.Option(["--mode"], type=click.Choice(x["modes"]),
                              show_choices=x["show"], help="Processing mode")
        with click.Context(click.Command("build")) as ctx:
            return list(option.get_help_record(ctx))
    """, rows("modes show",
              (["a", "b"], True), (["new", "old"], False), (["one"], True),
              (["a", "b", "c"], False), (["live", "test"], True), (["draft"], False),
              (["day", "night"], False), (["hot", "cold"], True),
              (["en", "hi", "fr"], True), (["local"], False))),
    case("mode-flag", """
        import click
        option = click.Option(["--fast"], flag_value="fast", default=x["default"])
        command = click.Command("render", params=[option])
        with command.make_context("render", list(x["args"])) as ctx:
            return ctx.params["fast"]
    """, rows("default args", (True, []), (False, []), (None, ["--fast"]),
              ("slow", []), ("auto", ["--fast"]), ("", []),
              ("manual", []), (None, []), ("quiet", ["--fast"]), (True, ["--fast"]))),
    case("switch-value", """
        import click
        option = click.Option(["--color/--no-color"], default=x["default"])
        with click.Command("print", params=[option]).make_context("print", list(x["args"])) as ctx:
            return ctx.params["color"]
    """, rows("default args", (True, []), (False, []), (None, []), (None, ["--color"]),
              (True, ["--no-color"]), (False, ["--color"]),
              (None, ["--no-color"]), (True, ["--color"]),
              (False, ["--no-color"]), (None, ["--color", "--no-color"]))),
    case("bounded-integer", """
        import click
        return click.IntRange(-2, 9, clamp=True).convert(x, None, None)
    """, [-22, -2, 0, 9, "5", 4.75, -3, 2.5, "8", 18]),
    case("bool-token", """
        import click
        return click.BOOL.convert(x, None, None)
    """, ["true", "false", "1", "n", "off", "yes", "Y", "0", "ON", " No "]),
    case("choice-token", """
        import click
        return click.Choice(["Blue", "RED", "olive", "White", "Gold"],
                            case_sensitive=False).convert(x, None, None)
    """, ["blue", "RED", "OLIVE", "White", "gold", "bLUE", "Blue", "red", "white", "GOLD"]),
    case("argument-metavar", """
        import click
        arg = click.Argument([x["name"]], required=x["required"], **x["options"])
        return arg.make_metavar()
    """, rows("name required options",
              ("item", True, {}), ("build_id", False, {}), ("mode", True, {"metavar": "MODE"}),
              ("files", False, {"nargs": -1}), ("pair", True, {"nargs": 2}),
              ("place", False, {"metavar": "CITY"}),
              ("target", True, {}), ("triple", False, {"nargs": 3}),
              ("tags", True, {"nargs": -1}), ("key", True, {"metavar": "CODE"}))),
    case("command-summary", """
        import click
        command = click.Command("build", help=x["text"], deprecated=x["obsolete"])
        return command.get_short_help_str(limit=40)
    """, rows("text obsolete",
              ("Compile inputs.", False), ("Export data.", True), ("Inspect files. List all.", False),
              ("Generate the complete daily status report for all teams.", True),
              ("Rescan", True), ("Validate arguments and print configuration.", False),
              ("Ship order.", True), ("Print the available versions.", False),
              ("Show help. Exit.", True), ("Read from the alternate configuration file.", False))),
    case("parse-time", """
        import click
        return click.DateTime().convert(x, None, None).isoformat()
    """, ["2024-04-01", "2000-02-29", "1970-01-01T00:00:00", "2023-12-31 23:59:59",
          "2021-02-01T12:10:00", "2025-08-31", "2020-02-29", "1999-12-31 23:59:59",
          "2001-05-04T03:02:01", "2020-08-15"]),
]


NETWORKX = [
    case("multipartite-size", """
        import networkx as nx
        graph = nx.complete_multipartite_graph(*x)
        return [len(graph), graph.number_of_edges()]
    """, [[2, 3], [-1, 4], [0, 2], [1, 1, 1], [3, 0, 2], [5, -2],
          [1, 4], [2, -1], [0, 0, 3], [-2, 5, 3]]),
    case("bipartite-name", """
        import networkx as nx
        return nx.complete_bipartite_graph(*x).name
    """, [[2, 3], [0, 2], [3, 0], [1, 1], [2, 2], [1, 5],
          [2, 4], [4, 0], [0, 3], [3, 3]]),
    case("breadth-first-edges", """
        import networkx as nx
        graph = nx.cycle_graph(x["n"])
        kwargs = {"sort_neighbors": sorted} if x["ordered"] else {}
        return [list(pair) for pair in nx.generic_bfs_edges(graph, 1, **kwargs)]
    """, rows("n ordered", (3, True), (4, False), (5, True), (6, False), (7, True),
              (8, False), (9, False), (10, True), (11, False), (12, True))),
    case("degree-product", """
        import networkx as nx
        graph = nx.path_graph(x["n"])
        return nx.s_metric(graph, **x["options"])
    """, rows("n options", (2, {}), (3, {"normalized": False}), (4, {}), (5, {}),
              (6, {"normalized": False}), (7, {}), (8, {"normalized": False}),
              (9, {}), (10, {}), (11, {"normalized": False}))),
    case("strong-components", """
        import networkx as nx
        graph = nx.DiGraph()
        graph.add_nodes_from(range(x["n"]))
        graph.add_edges_from((i, i + 1) for i in range(x["n"] - 1))
        graph.add_edge(1, 0)
        fn = (nx.strongly_connected_components_recursive if x["recursive"]
              else nx.strongly_connected_components)
        return sorted(sorted(c) for c in fn(graph))
    """, rows("n recursive", (3, True), (4, False), (5, False), (6, True),
              (7, True), (8, False), (9, False), (10, True), (11, True), (12, False))),
    case("node-link-export", """
        import networkx as nx
        graph = nx.path_graph(x["n"])
        return nx.node_link_data(graph, **x["options"])
    """, rows("n options", (0, {}), (1, {"link": "paths"}), (2, {}), (3, {"link": "links"}),
              (4, {"source": "from", "target": "to"}), (5, {}),
              (6, {"link": "arcs"}), (7, {}), (8, {"source": "a", "target": "b"}),
              (9, {"link": "links"}))),
    case("simple-routes", """
        import networkx as nx
        graph = nx.cycle_graph(x["n"])
        return sorted(nx.all_simple_paths(graph, 0, x["to"]))
    """, rows("n to", (3, 0), (4, 1), (5, 0), (6, 3), (7, 2), (8, 0),
              (4, 0), (5, 1), (6, 0), (7, 6))),
    case("triplet-count", """
        import networkx as nx
        graph = nx.DiGraph()
        graph.add_nodes_from(range(x))
        return sum(1 for _ in nx.triads.all_triplets(graph))
    """, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
    case("tree-count", """
        import networkx as nx
        return sum(1 for _ in nx.nonisomorphic_trees(x["n"], **x["options"]))
    """, rows("n options", (2, {}), (3, {"create": "graph"}), (4, {"create": "matrix"}),
              (5, {}), (6, {"create": "graph"}), (7, {}),
              (4, {}), (5, {"create": "matrix"}), (6, {}), (7, {"create": "graph"}))),
    case("weighted-distance", """
        import networkx as nx
        graph = nx.Graph()
        graph.add_weighted_edges_from([(0, 1, x[0]), (1, 2, x[1]), (0, 2, x[2])])
        return nx.shortest_path_length(graph, 0, 2, weight="weight")
    """, [[0, 0, 1], [1, 2, 3], [2, 1, 8], [0.5, 2.25, 1], [1, 1, 0], [8, 7, 4],
          [1, 4, 3], [3, 4, 9], [0, 7, 0], [0.25, 1.25, 2]]),
]


BABEL = [
    case("calendar-week", """
        from datetime import date
        from babel.dates import format_date
        return format_date(date.fromisoformat(x["date"]), "YYYY-'W'ww", locale=x["locale"])
    """, rows("date locale", ("2020-12-31", "de_DE"), ("2019-12-30", "en_US"),
              ("2021-01-01", "fr_FR"), ("2021-07-15", "en_GB"), ("2022-01-02", "en_US"),
              ("2023-01-01", "de_DE"), ("2024-12-30", "de_DE"), ("2021-01-03", "en_GB"),
              ("2022-07-16", "en_US"), ("2023-12-31", "fr_FR"))),
    case("localized-clock", """
        from datetime import datetime
        from babel.dates import format_time
        instant = datetime(2020, 5, 2, x["hour"], 7, 30)
        return format_time(instant, format=x["style"], locale=x["locale"])
    """, rows("hour locale style", (12, "en_US", "short"), (0, "de_DE", "medium"),
              (10, "es_MX", "short"), (19, "fr_FR", "short"), (8, "hi_IN", "medium"),
              (1, "en_GB", "medium"), (23, "en_US", "medium"), (7, "en_IN", "short"),
              (9, "fr_CA", "short"), (14, "de_DE", "short"))),
    case("relative-duration", """
        from datetime import timedelta
        from babel.dates import format_timedelta
        return format_timedelta(timedelta(seconds=x["seconds"]), format=x["style"],
                                add_direction=x["direction"], locale=x["locale"])
    """, rows("seconds locale style direction",
              (60, "en_US", "short", True), (-7200, "fr_FR", "long", True),
              (3600, "en_US", "narrow", False), (180, "de_DE", "short", False),
              (-600, "en_US", "narrow", True), (86400, "ja_JP", "long", False),
              (7200, "en_US", "narrow", True), (-60, "de_DE", "short", True),
              (120, "en_US", "long", True), (30, "fr_FR", "short", False))),
    case("localized-date", """
        from datetime import date
        from babel.dates import format_date
        return format_date(date(2024, x["month"], 2), x["style"], locale=x["locale"])
    """, rows("month locale style",
              (2, "en_US", "short"), (3, "de_DE", "full"), (6, "es_ES", "medium"),
              (7, "fr_CA", "long"), (8, "ja_JP", "full"), (12, "zh_CN", "medium"),
              (1, "en_IN", "short"), (3, "it_IT", "long"), (9, "es_ES", "medium"),
              (10, "zh_CN", "full"))),
    case("money-display", """
        from babel.numbers import format_currency
        return format_currency(x["amount"], x["code"], locale=x["locale"])
    """, rows("amount code locale",
              (24.25, "USD", "en_US"), (-2, "INR", "hi_IN"), (5001, "JPY", "ja_JP"),
              (15.375, "EUR", "fr_FR"), (0, "EGP", "ar_EG"), (700, "GBP", "en_GB"),
              (901.6, "JPY", "ja_JP"), (-45.25, "EUR", "de_DE"),
              (100000, "INR", "en_IN"), (25, "USD", "ar_EG"))),
    case("grouped-decimal", """
        from babel.numbers import format_decimal
        return format_decimal(x["value"], locale=x["locale"], group_separator=x["group"])
    """, rows("value locale group", (0, "en_US", True), (1234.5, "fr_FR", True),
              (-5.625, "de_DE", False), (101010.25, "hi_IN", True), (3250, "ar_EG", True),
              (-1456, "es_ES", False), (-0.01, "en_US", True), (9999, "es_ES", True),
              (1234567.8, "en_IN", True), (42.5, "ar_EG", False))),
    case("territory-name", """
        from babel import Locale
        return Locale.parse(x["locale"]).territories[x["territory"]]
    """, rows("locale territory", ("en_US", "IN"), ("en_US", "TR"), ("fr_FR", "GB"),
              ("de_DE", "US"), ("en_US", "CZ"), ("en_GB", "SZ"),
              ("en_GB", "TR"), ("fr_FR", "TR"), ("de_DE", "CZ"), ("en_US", "CI"))),
    case("measurement", """
        from babel.units import format_unit
        return format_unit(x["quantity"], "length-meter", length=x["style"], locale=x["locale"])
    """, rows("quantity locale style", (1, "en_US", "long"), (3.5, "en_US", "short"),
              (12, "fr_FR", "narrow"), (-2, "de_DE", "short"), (1, "pl_PL", "long"),
              (0, "es_ES", "long"), (4, "pl_PL", "long"), (0.25, "fr_FR", "short"),
              (2, "en_US", "narrow"), (900, "de_DE", "long"))),
    case("conjunction-list", """
        from babel.lists import format_list
        return format_list(x["items"], locale=x["locale"])
    """, rows("locale items", ("en_US", ["A", "B", "C"]), ("de_DE", ["red", "blue"]),
              ("fr_FR", ["A"]), ("es_ES", ["uno", "dos", "tres"]), ("en_GB", ["A", "B"]),
              ("zh_CN", ["甲", "乙", "丙"]), ("en_GB", ["A", "B", "C"]),
              ("fr_FR", ["A", "B", "C", "D"]), ("en_US", ["A", "B"]), ("ja_JP", ["青", "緑"]))),
    case("plural-category", """
        from babel import Locale
        return Locale.parse(x["locale"]).plural_form(x["count"])
    """, rows("count locale", (0, "en_US"), (1, "fr_FR"), (2, "pl_PL"), (5, "ar_EG"),
              (1.5, "cs_CZ"), (1000000, "es_ES"), (0, "fr_FR"), (3, "ar_EG"),
              (1000000, "fr_FR"), (2.5, "pl_PL"))),
]


FAMILIES = {
    "click": {"versions": ["8.1.8", "8.2.1", "8.3.1"], "requires": [], "procedures": CLICK},
    "networkx": {"versions": ["3.2.1", "3.4.2", "3.6.1"], "requires": [], "procedures": NETWORKX},
    "babel": {"versions": ["2.10.3", "2.14.0", "2.17.0"],
              "requires": ["pytz==2025.2"], "procedures": BABEL},
}
