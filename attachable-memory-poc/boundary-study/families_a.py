"""Directed migration fixtures. Importing this module only builds JSON values."""
from textwrap import dedent, indent


def procedure(name, body, bank, queries):
    source = "def run(x):\n" + indent(dedent(body).strip(), "    ") + "\n"
    return {"name": name, "source": source, "bank": bank, "queries": queries}


PACKAGING = [
    procedure("display-release", """
        from packaging.version import parse
        return str(parse(x))
    """, ["1.0", "2021.03", "v4.0rc1", "nightly", "1.0-final", "0.8+linux"],
       ["3.1-dev2", "canary", "2.1-stable", "005.1"]),
    procedure("index-constraints", """
        from packaging.specifiers import SpecifierSet
        return sorted(str(s) for s in SpecifierSet(x))
    """, ["==1.*", ">=2.0,<4", "==nightly", "!=1.0rc1.*", "==1.2.post3", "~=4.5"],
       ["!=2.1.post2.*", "==trunk", ">=1,!=2.2.*", "~=3.4.0"]),
    procedure("equivalent-dependencies", """
        from packaging.requirements import Requirement
        return Requirement(x[0]) == Requirement(x[1])
    """, [["Nova", "nova"], ["blue_ray", "blue-ray"], ["arc", "arc"],
          ["flame>=1", "flame>=2"], ["ax[io]", "ax"], ["io.ext", "io-ext"]],
       [["Lake>=3", "lake>=3"], ["ray-cli", "ray_cli"], ["bee[docs]", "bee[tests]"], ["red", "reed"]]),
    procedure("matches-extra", """
        from packaging.markers import Marker
        return Marker('extra == "data-kit"').evaluate({"extra": x})
    """, ["data-kit", "Data-Kit", "data_kit", "datakit", "data-tools", "data.kit"],
       ["DATA-KIT", "data__kit", "kit-data", "datas-kit"]),
    procedure("release-eligible", """
        from packaging.specifiers import Specifier
        return Specifier(x["bound"]).contains(x["release"])
    """, [{"bound": b, "release": r} for b, r in [
          ("<3rc2", "3rc1"), (">2", "2.1a1"), (">1a2", "1b1"),
          (">=0.9", "1.0"), ("<4.1b1", "3.9"), ("<5", "4.2")]],
       [{"bound": b, "release": r} for b, r in [
          (">2rc1", "2rc2"), ("<8b3", "8b2"), ("<1.3", "1.2.1"), (">2.1", "3.1a1")]]),
    procedure("choose-candidates", """
        from packaging.specifiers import SpecifierSet
        return list(SpecifierSet(x[0]).filter(x[1]))
    """, [["~=1.0", ["1.0", "1.8", "2"]], ["<2rc3", ["2rc1", "1.6"]],
          ["!=4.*", ["3.0", "4.2"]], [">7a1", ["7a2", "8"]],
          ["==1.0.*", ["1", "1.0.1"]], ["", ["3b2", "3"]]],
       [["<6rc2", ["6rc1", "5.4"]], [">2a3", ["2b1", "2.1"]],
        ["~=1.4.0", ["1.4", "1.5"]], ["!=9.*", ["8.9", "10"]]]),
    procedure("package-index-key", """
        from packaging.utils import canonicalize_name
        return canonicalize_name(x)
    """, ["Data.Warehouse", "tux", "Red___Blue", "json-IO", "reader_2", "Flare..CLI"],
       ["Kite.Gen", "N_N-8", "piano", "HTTP---Adapter"]),
    procedure("wheel-manifest", """
        from packaging.utils import parse_wheel_filename
        name, version, build, tags = parse_wheel_filename(x)
        return [name, str(version), list(build), sorted(map(str, tags))]
    """, ["nova-1.2-py3-none-any.whl", "ivy-3.0-1-py3-none-any.whl",
          "tiny_cli-1.0-py2.py3-none-any.whl", "ax-2.4.1-cp312-abi3-win_amd64.whl",
          "Leaf-0.1-py3-none-any.whl", "orbit-5.1.dev4-py3-none-any.whl"],
       ["key_ring-2.7-py3-none-any.whl", "dune-4.1-2b-py3-none-any.whl",
        "Ocean-3.2rc2-py3-none-any.whl", "ivy-1.8.3-cp311-abi3-manylinux_2_17_x86_64.whl"]),
    procedure("format-environment-rule", """
        from packaging.markers import Marker
        return str(Marker(x))
    """, ["extra == 'test_docs'", "extra != 'Docs'", "python_version >= '3.8'",
          "os_name == 'posix'", "extra == 'a.b'", "sys_platform == 'win32'"],
       ["extra == 'Map.Tools'", "extra != 'gpu_ext'", "python_version < '3.13'", "os_name != 'nt'"]),
    procedure("epoch-prefix-match", """
        from packaging.specifiers import Specifier
        return Specifier(x[0]).contains(x[1])
    """, [["==1!1.0.*", "1!1"], ["==2!3.*", "2!3.4"], ["==2.0.*", "2"],
          ["!=3!2.0.0.*", "3!2.0"], ["==1.0.*", "1.2"], ["==1!4.1.*", "1!4.1.5"]],
       [["==2!7.0.*", "2!7"], ["!=1!3.0.0.*", "1!3.0"], ["==5.0.*", "5.0.2"], ["==1!1.*", "4!1"]]),
]


MARSHMALLOW = [
    procedure("duration-microseconds", """
        from marshmallow import fields
        duration = fields.TimeDelta().deserialize(x)
        return round(duration.total_seconds() * 1_000_000)
    """, [-3.0, 0, 8, 10.25, -17.75, 120.0], [-2.75, 8.5, 11.0, 95]),
    procedure("serialize-flag", """
        from marshmallow import fields
        return fields.Boolean().serialize("active", {"active": x})
    """, [True, False, 0, "no", "yes", "off"], [1, "false", "ON", "0"]),
    procedure("calendar-day", """
        from marshmallow import fields
        return fields.Date().deserialize(x).isoformat()
    """, ["2022-04-03", "2018-3-7", "2020-02-29", "2023-10-4", "1999-12-01", "2024-8-23"],
       ["2032-02-29", "2020-8-6", "2022-10-3", "2021-12-11"]),
    procedure("local-appointment", """
        from marshmallow import fields
        return fields.DateTime().deserialize(x).isoformat()
    """, ["2022-03-01T14:02:01", "2023-4-9 7:08", "2022-11-03T14:10:33Z",
          "2021-10-09 13:50:24.25", "2019-03-08T2:15", "2024-03-11T20:00:00+01:00"],
       ["2022-10-15 14:07", "2025-3-6T11:21", "2010-05-03T5:14:05", "2030-12-03T12:33:00Z"]),
    procedure("coerce-prices", """
        from marshmallow import fields
        return [str(p) for p in fields.List(fields.Decimal(places=2)).deserialize(x)]
    """, [["12.451"], ["4.10", "4.20"], [4.5], [15, -10], ["0.00"], []],
       [["12.459"], [0], [4.55, 2.3], ["11", "12", "13.2"]]),
    procedure("quantity-defaults", """
        from marshmallow import Schema, fields
        stock = Schema.from_dict({"qty": fields.Integer(**x["options"])})
        return stock().load(x["row"])
    """, [{"options": options, "row": row} for options, row in [
          ({}, {"qty": 5}), ({"load_default": 8}, {}), ({"missing": 2}, {}),
          ({"allow_none": True}, {"qty": None}), ({"missing": 7}, {"qty": "4"}), ({}, {})]],
       [{"options": options, "row": row} for options, row in [
          ({"missing": 3}, {}), ({"missing": 1}, {"qty": "7"}),
          ({"load_default": 5}, {}), ({}, {"qty": "12"})]]),
    procedure("event-duration", """
        from marshmallow import fields
        options = {"serialization_type": float} if x.get("precise") else {}
        return fields.TimeDelta(precision="minutes", **options).deserialize(x["minutes"]).total_seconds()
    """, [{"minutes": 3}, {"minutes": 0, "precise": False}, {"minutes": 30.5, "precise": True},
          {"minutes": -1.5}, {"minutes": 10.0}, {"minutes": 15, "precise": True}],
       [{"minutes": 14, "precise": True}, {"minutes": 60}, {"minutes": 2.5}, {"minutes": 7, "precise": False}]),
    procedure("publish-profile", """
        from marshmallow import Schema, fields
        class Profile(Schema):
            handle = fields.Str()
            display = fields.Function(lambda row: row["handle"].upper())
        settings = {"context": x["context"]} if "context" in x else {}
        return Profile(**settings).dump(x)
    """, [{"handle": "sky"}, {"handle": "fern", "context": {}}, {"handle": "taro"},
          {"handle": "ada", "context": {"lang": "en"}}, {"handle": "Lin"}, {"handle": "nova"}],
       [{"handle": "bay", "context": {}}, {"handle": "sora", "context": {"lang": "fr"}},
        {"handle": "yu"}, {"handle": "rook"}]),
    procedure("coordinate-map", """
        from marshmallow import fields
        pairs = fields.List(fields.Integer())
        return fields.Dict(keys=fields.String(), values=pairs).deserialize(x)
    """, [{"e": [1, 2]}, {"n": ["7", "8"]}, {"coord": []}, {}, {"a": [1], "b": [-1]}, {"e": [0]}],
       [{"coord": [2, 4]}, {"e": ["3"]}, {"n": [0, -4]}, {"a": [], "b": ["2", "1"]}]),
    procedure("annotate-text", """
        from marshmallow import fields
        field = fields.String(**x.get("options", {}))
        return {"content": field.deserialize(x["text"]), "schema": field.metadata}
    """, [{"text": "lake"}, {"text": "book", "options": {}}, {"text": "elm", "options": {"label": "Tree"}},
          {"text": "new", "options": {"metadata": {"label": "Status"}}},
          {"text": "red", "options": {"description": "Color"}}, {"text": "", "options": {"allow_none": True}}],
       [{"text": "april", "options": {"label": "Month"}}, {"text": "pear", "options": {"description": "Fruit"}},
        {"text": "bird", "options": {"metadata": {"label": "Class"}}}, {"text": "fox"}]),
]


WERKZEUG = [
    procedure("negotiate-language", """
        from werkzeug.http import parse_accept_header
        return [[language, quality] for language, quality in parse_accept_header(x)]
    """, ["en,fr;q=0.6", "it;q=.8", "es;q=2", "fr,en;q=0", "de;q=0.75", "hi,*;q=0.1"],
       ["en;q=.9", "nl;q=1.5", "de,pl;q=0.3", "zh;q=1"]),
    procedure("content-options", """
        from werkzeug.http import parse_options_header
        kind, params = parse_options_header(x)
        return [kind, params]
    """, ["text/plain", "text/html; charset=utf-8", "image/png; flag", "text/plain; offset=",
          'application/json; profile="app v2"', "image/jpeg; mode=raw"],
       ["text/csv; header", "text/html; name=", "application/xml; charset=UTF-8", 'text/markdown; theme="black"']),
    procedure("export-parameters", """
        from werkzeug.http import dump_options_header
        return dump_options_header("report", dict(sorted(x.items())))
    """, [{"format": "pdf"}, {"draft": None}, {"title": ""}, {"name": "June report"},
          {"lang": "fr", "offset": None}, {"name": "final"}],
       [{"preview": None}, {"file": ""}, {"name": "July report"}, {"format": "json"}]),
    procedure("format-link-properties", """
        from werkzeug.http import dump_header
        return dump_header(dict(sorted(x.items())))
    """, [{"rel": "next"}, {"title": "New report"}, {"title*": "June Plan"}, {"rev": None},
          {"lang": ""}, {"group": "notes", "role": "reader"}],
       [{"title*": "Blue Sea"}, {"label": ""}, {"title": "Draft 1"}, {"rel": "prev"}]),
    procedure("parse-attributes", """
        from werkzeug.http import parse_dict_header
        return parse_dict_header(x)
    """, ["lang=en", "a=1, b=2", "title*=utf-8''caf%C3%A9", "flag", 'a="red, blue"', "name*=UTF-8''La%20Mer"],
       ["name*=utf-8''M%C3%BCnchen", "title*=utf-8''Plan%20B", 'role="product owner"', "kind=leaf, next=tree"]),
    procedure("read-cache-policy", """
        from werkzeug.http import parse_cache_control_header
        policy = parse_cache_control_header(x)
        return [policy.max_age, policy.no_cache, policy.max_stale, policy.min_fresh]
    """, ["max-age=60", "no-cache", "max-stale", "min-fresh=3", "max-age", "public"],
       ["max-age=90", "no-cache, max-stale", "min-fresh", "no-store, max-age=120"]),
    procedure("download-path", """
        from werkzeug.urls import iri_to_uri
        return iri_to_uri(x)
    """, ["https://example.org/a", "https://example.org/a b", "/items/one+two", "/docs/東京",
          "/new?q=piano+lesson", "/pages/[draft]"],
       ["/images/a+b", "/about/team", "/reviews/école", "https://example.org/items/[v2]?q=a+b"]),
    procedure("query-export", """
        from werkzeug.urls import url_encode
        return url_encode(sorted(x.items()))
    """, [{"q": "paper"}, {"q": "blue lake"}, {"k": "x", "s": "b"}, {"x": "+"}, {"day": "03"}, {"q": "Lyon"}],
       [{"q": "tree"}, {"s": "user profile"}, {"page": "2", "q": "train"}, {"city": "Zürich"}]),
    procedure("preferred-language", """
        from werkzeug.wrappers import Request
        request = Request.from_values(headers={"Accept-Language": x})
        return request.accept_languages.best_match(["en", "nl", "de", "fr"])
    """, ["en", "de-DE", "fr-CA, en;q=0.3", "da, nl", "*", "zh, en;q=1.2"],
       ["en-GB, fr", "de;q=.5", "zh, fr;q=2", "nl, en;q=0.9"]),
    procedure("typed-page", """
        from werkzeug.datastructures import MultiDict
        return MultiDict([("page", value) for value in x]).getlist("page", type=int)
    """, [["1"], ["2", "03"], ["10", "none"], [], [4], ["-3", "0"]],
       [["9"], ["new", 5], [1.75, 9], ["12", "13", "14"]]),
]


FAMILIES = {
    "packaging": {"versions": ["21.3", "23.2", "25.0"], "requires": ["pyparsing==3.2.3"],
                  "procedures": PACKAGING},
    "marshmallow": {"versions": ["3.19.0", "3.26.1", "4.0.1"], "requires": ["packaging==24.2"],
                    "procedures": MARSHMALLOW},
    "werkzeug": {"versions": ["2.2.3", "2.3.8", "3.1.3"], "requires": ["MarkupSafe==2.1.5"],
                 "procedures": WERKZEUG},
}
