# When should a saved procedure be reused after an upgrade?

**The boundary policy preserved 21 more results than full validation, at the cost of one accepted change and 41 more library calls.** Across 230 eligible requests it preserved 167 earlier results, versus 146 for full replay. It reduced unnecessary refusals from 41 to 20. It missed a change to Arabic currency formatting. The [prespecified efficiency target](PROTOCOL.md) failed. Charged calls rose 5.3% from 773 to 814 instead of falling at least 25%.

**Automatic retirement stopped repeat rejections but could not detect the accepted change.** Neither tuned strategy had a visible downstream rejection, so retirement made no difference to their scores. Under the earlier one-nearest-probe policy, a real Marshmallow rejection triggered a durable refusal after reopening the file. A separate experiment with deliberately temporary failures shows the downside of retiring every failed receipt.

![Preserved results, unsafe reuse and library calls by policy](figures/boundary-outcomes.svg)

## What the host remembers

The existing SQLite `.nmem` file stores a procedure, old successful reference calls, declared environment, and evidence for an exact request. The [boundary selector](../src/attachable_memory/boundaries.py) groups inputs by properties such as field presence, integral or fractional values, and text structure. It checks nearby probes in the matching group and falls back to full replay when the group is absent. This happened on 30 of 230 eligible requests. A group can miss the property that actually controls behavior.

The [retirement host](../src/attachable_memory/retirement.py) writes a durable negative record on rejection, exception or a malformed observation. Its scope includes the exact input, validator, procedure and environment generation. The record survives file closure and eviction of the original approval. Reopening a file and refusing a known failure prevents another execution. The refusal leaves the original task incomplete.

## First requests after upgrading

These outcomes come from a deterministic host replay of actual library calls. Each row covers the same 230 requests. A correct reuse preserves the previous version's exact JSON result. A change can be an intended upstream fix. “Unsafe” in the [analysis](evidence/analysis.json) combines an accepted change and a visible rejection. The two refusal columns distinguish cases where executing would have changed or rejected the result from those where it would have matched.

| Policy | Preserved | Accepted change | Rejected | Appropriate refusal | Unnecessary refusal | New probes | Charged calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unchecked | 187 | 18 | 25 | 0 | 0 | 0 | 230 |
| Retire all upgraded procedures | 0 | 0 | 0 | 43 | 187 | 0 | 0 |
| One representative | 174 | 7 | 17 | 19 | 13 | 60 | 618 |
| Nearest one | 180 | 6 | 1 | 36 | 7 | 175 | 722 |
| Boundary cap one | 180 | 5 | 1 | 37 | 7 | 205 | 751 |
| Random four, original seed | 149 | 1 | 0 | 42 | 38 | 193 | 703 |
| Full replay, nearest order | 146 | 0 | 0 | 43 | 41 | 267 | 773 |
| Full replay, original order | 146 | 0 | 0 | 43 | 41 | 267 | 773 |
| Trace affected | 146 | 0 | 0 | 43 | 41 | 267 | 773 |
| Tuned boundary | **167** | **1** | **0** | **42** | **20** | **286** | **814** |

The [development comparison](evidence/tuning.json) selected a cap of six for nearest, boundary and random. Tuned nearest therefore equals full replay. All 348 successful evaluation references were flagged as affected or unknown by the coarse Python file trace, giving the same plans. Across five tuned random seeds all reference banks were also checked up to the first mismatch. They reproduced full replay's decisions, with 256–284 new probes (mean 270). The older fixed random-four baseline uses seed 271828. Boundary caps apply inside covered groups only. In development, cap six beat four for boundary by a single probe with identical task outcomes.

| Held-out family | Eligible | Preserved, full → boundary | Unneeded refusals, full → boundary | Unsafe, full → boundary | New probes, full → boundary |
| --- | ---: | ---: | ---: | ---: | ---: |
| Marshmallow | 80 | 48 → 56 | 14 → 6 | 0 → 0 | 84 → 97 |
| NetworkX | 70 | 42 → 52 | 10 → 0 | 0 → 0 | 82 → 89 |
| Babel | 80 | 56 → 59 | 17 → 14 | 0 → 1 | 101 → 100 |

The paired increase in preserved results was 9.13 percentage points. A hierarchical bootstrap resampling families and then procedures within families gave a descriptive 95% interval of +3.51 to +15.87 points. The unsafe difference was +0.43 points with an interval of 0 to +1.72. Both transitions and their requests move together. Three test families provide little information about rare failures. The zero observed misses for full validation do not establish safety on other inputs.

**Additional analysis after seeing outcomes.** Matching the number of planned checks per request and choosing the nearest probes regardless of class yielded 166 preserved results, one accepted change and 289 acquisitions. Boundary selection obtained 167, one and 286. It recovered two valid requests but refused one additional valid request, and traded one missed change for a different one. Planned count itself still uses boundary information. This diagnostic weakens the case that choosing probes by class explains most of the gain over full replay.

## Where the difference came from

In Marshmallow 4.0.1, passing a legacy context option caused profile serialization to fail. Full replay rejected the entire procedure after seeing one such probe. The boundary policy kept context-free requests separate and preserved two additional profiles in that transition.

In Babel 2.14.0, the amount and currency symbol for USD 25 in the Egyptian Arabic locale changed order. A failing check for zero Egyptian pounds in the same locale was already cached. The boundary rule excluded it because zero and positive values were in different groups. Two positive integral probes in other locales passed. The call returned successfully, so the failure-aware host saw no error. The [live demonstration](LIVE.md) repeated the changed output after reopening. A host with an external reference could report a failed postcondition and block the next attempt. That assisted step was outside the automatic policy.

## Reopening the file

| Policy | Repeated visible errors, off → on | Repeated accepted changes, off → on | Preserved on repeat, off → on |
| --- | ---: | ---: | ---: |
| Full / tuned nearest | 0 → 0 | 0 → 0 | 146 → 146 |
| Tuned boundary | 0 → 0 | 1 → 1 | 167 → 167 |
| Nearest one | 1 → 0 | 6 → 6 | 180 → 180 |
| Boundary cap one | 1 → 0 | 5 → 5 | 180 → 180 |
| One representative | 17 → 0 | 7 → 7 | 174 → 174 |

The two cap-one arms encountered the same Marshmallow one-digit hour rejection. These counts overlap across policies. The 19 retirement events across all materialized arms came from 17 distinct request-transition pairs. No new probes were needed for exact repeats. The [six additional live library calls](evidence/live.json) confirm the two selected mechanisms with a cold file and real callbacks. They add no independent benchmark cases.

**Temporary failure stress test.** For each of the 51 procedure-transitions with a correct repeatable boundary reuse, the host injected one first-call rejection and retained the successful second observation. With retirement disabled, 51/51 recovered. With retirement enabled, 0/51 recovered. This deliberately adverse scenario measures the cost of an indiscriminate rule. It does not estimate transient failure prevalence. A deployment should distinguish temporary problems from confirmed incompatibility and require a separate check for silently changed outputs.

## Accounting and controls

Each validating strategy is charged 360 old reference attempts, including failures, plus newly acquired target probes and admitted downstream calls. Boundary costs 360 + 286 + 168 = 814. Full costs 360 + 267 + 146 = 773. The corresponding two-pass totals are 982 and 919. Unchecked reuse and blanket retirement require no probe preparation. A blocked request contributes zero execution calls and zero completions.

Boundary planned 812 cache reads and consumed 652 observations. Full planned 1,356 reads and consumed 960 observations. Full replay could reject a whole procedure from a single cached failure. Separate groups often required new observations, explaining the higher acquisition count despite lower consumption. Each strategy started cold per procedure-transition. These are modeled library calls. Cache reads, storage, source inspection, tuning and elapsed time have different units and are outside that total. No speedup was measured.

Each of nine policies used actual `.nmem` and matched JSON stores for both retirement settings. The 2,070 policy-request pairs matched on normalized decisions and payloads through reopen. For the guarded boundary arm, 60 individual closed SQLite files totaled 3,481,600 bytes versus 500,945 bytes of JSON. The guarded full-replay files totaled 3,350,528 versus 543,467 bytes. Per-file overhead, history and persistence guarantees differ. The temporary databases were removed. Offline checks reconstruct JSON size and only check the plausibility of historical SQLite allocations.

[SEPM and LangGraph](evidence/systems.json) each matched 920/920 checks for exact retrieval and a changed binding over 460 supplied snapshots. These comprised 354 approvals, 105 ordinary refusals and **one retirement marker**. SEPM used its native context filter after direct insertion. LangGraph used its SQLite store and an application filter. Neither baseline had to discover a failure, learn the procedure or choose a probe. This comparison supports equivalent storage of supplied evidence. It gives no file-format accuracy advantage.

## Study boundaries

The [study design](PROTOCOL.md) and [development choices](evidence/tuning.json) were committed before their respective runs. The grid covers 60 authored procedures, six new families and 12 selected upgrades. Packaging, Werkzeug and Click supplied 232 eligible development requests. The final families supplied 230 of 240 possible requests. Ten NetworkX inputs failed under their old version and were excluded. Twelve old evaluation probes failed and were omitted. All 60 evaluation procedure-transitions retained enough reference probes.

The [development](evidence/dev-grid.json) and [evaluation](evidence/eval-grid.json) grids contain 3,600 real executions across 18 environments. All 1,800 paired repeats matched. The same inputs recur across versions. These directed procedures were informed by upstream tests and migration notes ([sources A](FAMILIES_A.md), [sources B](FAMILIES_B.md)). The holdout applies to policy tuning. It cannot establish generalization to arbitrary LLM tools, independent families beyond this sample, or stateful operations. No language model chose probes or performed repairs.

The evidence supports a scoped persistence mechanism and a measurable tradeoff between coverage and compatibility. It does not support a new memory architecture, broad cost savings, or unconditional retirement as a reliable default. A stronger paper would need externally validated outcomes, a broader sample and a comparison against equally selective ordinary probes on a new split.

**Reproduction note.** The first Linux audit found a different representative probe for one Marshmallow procedure. The [offline replay](replay_math.py) now evaluates logarithms at high precision before rounding to binary64. It reproduces the original decisions and receipt hashes without changing the collected evidence. Native nearest-neighbor rankings can vary at near ties. See the [verification instructions](README.md#checking-the-evidence-offline) for the platform comparison.

[Reproduction and API](README.md) · [Checked analysis](evidence/analysis.json) · [Per-request decisions](evidence/results.json) · [Live callback study](LIVE.md)
