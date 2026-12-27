# Fixture provenance for packaging, marshmallow and Werkzeug

These are 30 small, purpose-written Python procedures. Each has six reference
inputs and four disjoint downstream inputs. Within a library we reuse the same
procedures and inputs across both selected version transitions. Versions are
ordered snapshots and can skip intervening releases. We designed cases using
older public tests and upstream change notes. We did not copy upstream code,
collect a random workload or assume that the procedure author was unaware of
the documented changes. These families are new to the selector evaluation.

The objective is preserving the old call's JSON result, including value types.
An upstream bug fix or an intentional change can violate this objective.
Rejections by the old version are recorded separately and cannot serve as
successful references. Query eligibility is specific to each transition.

## Packaging

The [21.3 specifier tests](https://github.com/pypa/packaging/blob/21.3/tests/test_specifiers.py)
motivate specifier membership, filtering and prefix matching. The
[release notes](https://packaging.pypa.io/en/stable/changelog.html) describe
changes to legacy versions and specifiers, equality, extras normalization,
epoch handling and prerelease bounds. The fixtures mix these cases with
ordinary names, valid wheel filenames and representative stable releases.
We use explicit marker environments for extra evaluation and sort unordered
tags and constraints. Pyparsing stays installed even after packaging drops it.

## Marshmallow

The [3.19.0 deserialization tests](https://github.com/marshmallow-code/marshmallow/blob/3.19.0/tests/test_deserialization.py)
motivate duration, calendar, decimal and structured-field cases. The
[release notes](https://marshmallow.readthedocs.io/en/stable/changelog.html)
motivate mixing integral and fractional durations, padded and unpadded ISO
strings, typed and string flags, and the optional use of legacy field or schema
arguments. Configuration is part of the input, including cases with omitted
keys, empty mappings and explicit defaults. Packaging is pinned separately
in these environments. Marshmallow and packaging therefore share an upstream
dependency even though their procedures exercise different APIs.

## Werkzeug

The [2.2.3 HTTP tests](https://github.com/pallets/werkzeug/blob/2.2.3/tests/test_http.py)
motivate language preferences and header parsing. The
[release notes](https://werkzeug.palletsprojects.com/en/stable/changes/)
motivate optional parameters, empty values, quality weighting, encoding,
cache directives and legacy URL helpers. Language preferences and negotiation
exercise related code, so individual procedures are not independent samples.
All URL and header operations use local strings. The request wrapper constructs
an in-memory request. No HTTP client or server is used.

## Interpretation

The first transition in one family can be much less disruptive than its
second. A removed API can break every case, whereas a parser can change only
on a subset. The procedure mix deliberately includes both types of change and
ordinary paths. Variation in the source of change, cluster size, and frequency
of repeated inputs limits extrapolation to real agent workloads.
