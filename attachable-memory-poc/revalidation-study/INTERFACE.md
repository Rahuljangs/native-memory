# Standard tool interface and local constrained decoding

This is a new, separately recorded interface ablation. The old transfer study,
its strict tool notation, prompts and receipts remain unchanged.

Every call now uses one envelope:

    {"tool":"read_facts","arguments":{}}

The public schema is JSON Schema draft 2020-12: required fields, scalar enums,
constants, object properties, array item schemas and additionalProperties:false.
Abstention has arguments:{"missing":["fact:..."]}. Tool descriptions, selected
memory and explicit available/missing markers accompany the schema. Legacy
contract notation is translated to arguments_schema before the model sees it.
Invalid names, omitted fields, extra fields, wrong scalar types and invalid enums
are rejected. A rejected prompt-only output consumes one action; it must not be
repaired or retried without spending that action.

JSON Schema treats a numeric value such as 2.0 as an integer. The adapter
canonicalizes such valid numeric representations before invoking the frozen
Python simulator, whose scalar checks require Python type identity. This does
not fill omitted fields or change invalid/incorrect choices.

## Information and action availability

ToolInterface accepts only public_task, the common lightweight source manifest,
a selected memory note, and subsequently returned tool observations. It does not
accept private task snapshots or expected answers. It obtains a run schema from
a visible saved procedure or a returned get_contract observation. An observed
contract replaces a remembered contract. While the schema is unknown, run is
unavailable. This changes action availability from the original study, which
permitted arbitrary guesses at unknown schemas.

get_contract and read_facts remain available after earlier inspections; the
adapter does not plan the sequence or prevent wasteful repeat calls. Every enum
choice remains available, including wrong units, routes and locales. All
nonempty subsets and orderings of the public fact IDs are permitted in
abstention calls, regardless of source presence or whether facts have been read.
The current finite lab has two public fact IDs per family. A maximum of four is
enforced to bound exhaustive enumeration. The adapter never selects the right
missing dependency, checks the answer, removes a stale semantic choice, or forces
abstention. Missing facts can therefore still produce an accepted incorrect run,
and a premature or incorrect abstention can still fail.

The primary decoder comparison must use identical public schemas, component
markers, action availability, prompts, tokenizer settings and action budgets:

- prompt_only: ordinary greedy JSON generation. Invalid outputs are retained
  and counted as rejected actions.
- constrained: greedy generation with a token trie over canonical legal calls
  derived from those same schemas.

The finite call catalog is internal to the grammar; it is not duplicated in
either prompt. The grammar permits canonical object-key ordering and numeric
representations while preserving all finite semantic argument choices. It is a
syntax/interface intervention, not a general JSON-schema engine or a method for
discovering current facts.

## Decoder implementation and limits

constrained.generate uses the installed mlx_lm.generate.generate_step with
logits_processors, the existing backend model/tokenizer, a fresh public
backend.new_state() cache, and the backend's chunk size. Imports of MLX are lazy;
importing or testing these modules does not load a model or use a GPU. The caller
must own the shared GPU lock before calling generation.

At every token, impossible trie continuations receive negative infinity; the
remaining logits retain their model ordering. EOS is allowed only after a
complete call. EOS remains absorbing for the installed generator's one-token
lookahead. Tokenization must round-trip every canonical call exactly; otherwise
the decoder refuses to run. The token budget must accommodate every permitted
call plus EOS. Fresh-state prompt-only generation uses the same native iterator.

This is greedy token decoding, not scoring all complete calls and choosing their
most probable sequence. Canonical serialization can affect model choice. Masks
cannot ensure correct facts, correct calculations, successful task completion,
or sensible action ordering. The finite lab is deliberately bounded; these
helpers do not establish support for arbitrary string-valued tools.

Receipts should include each turn's public schema/state, the source of its run
contract, returned observations, unmodified generation, parsed call, translated
legacy call or rejection, and the legal-call count/digest returned by generation.
Keep private success/expected values out of model messages. Compare new
prompt-only with new constrained results to isolate decoding; comparisons with
old receipts combine decoding, schema presentation, missing-component markers
and changed action availability.

## Integration

    from interface import ToolInterface, InvalidCall, parse_call
    from constrained import generate

    interface = ToolInterface(public_task, public_manifest, selected_memory)
    payload = interface.prompt_payload()
    # The caller constructs the SAME messages for both decoder modes.
    generated = generate(backend, messages, mode="constrained",
                         allowed_calls=interface.allowed_calls(), max_tokens=192)
    action = parse_call(generated["text"])
    try:
        legacy_action = interface.to_legacy_action(action)
    except InvalidCall:
        legacy_action = {"tool": "__invalid_interface_schema__"}
    # Execute frozen simulator: even invalid calls spend budget.
    # Feed only result["observation"], never private evaluator fields.
    public_observation = interface.observe(result["observation"])

Refresh the public schema after a contract observation before the next turn.
Append the public observation and remaining budget to the model conversation;
never include evaluator success or expected output.

CPU checks:

    python3.12 -S -m unittest discover -s revalidation-study -p test_interface.py -v
