# Deterministic typed-memory compiler

`compile_memory(memory_spec, mode="canonical" | "materialized")` returns a
`CompilationResult` with `state_text`, `metadata`, and `trace`. This package uses
only the Python standard library. It does not load a model or receive a query,
answer option, oracle label, or inference result.

The input schema is `typed-record-memory-v1`, with a memory identity, tenant,
version, domain, records, and rules. Each record has a unique `id`, a `kind`, a
`key`, an integer `order`, and a schema-validated `value`. Optional `source`
strings remain in the provenance metadata. The declared domains are graph,
inventory, threshold, access, temporal, and fictional bio. Inventory requires
`rules={"complete_ledger": true}`; the other domains require an empty rules
object. Unknown overrides and unexpected fields fail validation.

The benchmark's optional `raw_text`, `representation`, and `split` fields do not
influence generated content. Optional `state_text` and `source` aliases must
match `raw_text` and the typed source respectively. Original input, original
records, normalized records, compiler source, output text, and derived trace
have separate SHA-256 receipts. The receipts establish byte/content identity,
not authenticity of the customer's facts.

Canonical mode sorts the source ledger and groups identical records at the
same order while retaining every original ID. It preserves superseded records.
Materialized mode appends query-independent default facts for every observed
entity, including unresolved results. It keeps the complete canonical ledger.
Derived facts have source IDs and reasons; they are explicitly not new source
records. A question that changes assumptions or omits records must recompute
from the ledger, rather than applying the unchanged default view.

## Conditional semantic preservation

For records with kind/key pair `k`, let `o(k)` be their greatest integer order.
The current candidate set is the set of distinct JSON values at `o(k)`. No
candidate means missing, and more than one candidate means a conflict. Physical
row order never decides a tie. Membership lists retain their JSON identity for
this test; their elements are used as a set only when applying an access rule.

Expanding a grouped ledger row into one record per retained ID reconstructs
every original typed `(id, kind, key, order, value)` tuple. Therefore, for any
set of excluded IDs, expansion followed by exclusion produces the same typed
records as excluding them from the original ledger. Selecting the greatest
order then gives the same current candidate sets. This is why dropping old
versions or dropping the IDs of duplicates would be unsound for these queries.

The default materialized facts follow finite algorithms under the schema's
explicit semantics:

- **Graph:** follow the unique current edge until a label. Induction on the
  remaining path length gives the terminal label. A visited-node set detects a
  cycle; a missing/conflicted node or simultaneous link and label is UNKNOWN.
- **Inventory:** sum the signed integer quantities of the current lots for an
  observed item. The complete-ledger assumption makes this finite sum the
  declared total. A conflicted lot taints each item named by any candidate;
  an absent item remains UNKNOWN.
- **Threshold:** multiply mg, g, and kg amounts by 1, 1000, and 1,000,000.
  These positive exact integer conversions preserve each strict or non-strict
  comparison. Missing or conflicted inputs remain UNKNOWN.
- **Access:** filter by membership, exclusions, resource and user, then take
  the greatest priority. A unique top effect is the result; opposing top effects
  are UNKNOWN, and no match is DENY. Membership must be known. Any potentially
  relevant conflicted input makes the result UNKNOWN, including lower-priority
  conflicts; this conservative rule is part of the declared schema.
- **Temporal:** partition time at every candidate endpoint. On each half-open
  segment, interval membership and priorities are constant, so the selected
  label is constant. Tied opposing labels, potentially active conflicted inputs,
  and uncovered time are UNKNOWN. Unlisted time is explicitly UNKNOWN.
- **Fictional bio:** walk parent links until the nearest explicit non-null
  requested field. Earlier ancestors cannot override that value. Required
  conflicts, missing ancestry and cycles before a value produce UNKNOWN.

These arguments establish the meanings of the compiler's default view,
conditional on the input contract. They do not prove that an LLM will use that
view correctly. They also do not make invalid real-world data true, establish
probability calibration, or prove equivalence for an arbitrary query language.

## Costs and validation

This is symbolic preprocessing for six supported schemas, not a learned memory
layer or a claim of architectural novelty. Canonical formatting can be shorter
or longer than the raw representation. Materialization adds facts and can
increase prefix size. Retaining history preserves counterfactual meaning but
limits compression. There is no promised accuracy, latency, or RAM reduction.
Inputs and derived fact counts have finite limits; this is not infinite memory.

Run CPU tests with:

```sh
.venv/bin/python -m unittest decision_memory_compiler.test_compiler -v
```

The tests cover source identity and nonmutation, rejected query/oracle fields,
alias consistency, conflict preservation, omission-sensitive history, 125
exhaustive three-node graphs, 60 randomized signed ledgers, 60 randomized
interval worlds, 108 exact threshold boundaries, access priorities/exclusions,
nearest-field inheritance, and 144 cases checked against the fixture author's
separate raw-record oracle. In the last test only, counterfactual plans modify
test input records before compilation; production compilation has no access to
those plans. No GPU or model output is involved in these tests.
