# Temporal rule-engine regression review

Date: 22 October 2026. Reviewed checkout: `integration/member-a-member-b`.

## Scope and result

Added **21 test methods** in `tests/unit/reasoning/temporal/test_regressions.py`:

- Seven regression methods currently fail against the unchanged production engine.
- Fourteen characterization/control methods pass.
- No tests are skipped or marked expected-failure to hide these reproductions.
- Every engine invocation checks that the request remains unchanged, including on exceptions.
- No rule-engine mocks, live model calls, database access, or new dependencies were used.

Production code and existing tests/fixtures were not modified. Three unrelated
relationship files were already modified when this review began and were left alone:

- `src/vnlegalagent/infrastructure/neo4j/relationship_store.py`
- `src/vnlegalagent/retrieval/relationship/agent.py`
- `src/vnlegalagent/retrieval/relationship/service.py`

## Evidence and expectation source

Read `rules.py`, temporal service/agent tests, all existing temporal rule tests,
`Change`, `ChangeNode`, `DocumentMetadata`, `TemporalValidityRequest`, hierarchy
and decision contracts, the handoff, and the temporal design specification.

The temporal design is in the original checkout at
`C:\DACN\VNLegalAgent\docs\superpowers\specs\2026-09-28-person-b-relationship-reasoning-design.md`,
section 3. It requires:

1. Source child events target their parent document.
2. Changes are ordered temporally and results describe the requested date.
3. Unresolved contradictions or insufficient evidence produce unknown with
   explanation and source IDs.
4. Hierarchy output includes effective text and validity dates where supported.
5. Unspecified boundary/precedence/restoration policies are not guessed.

The start-inclusive table is a **proposal**, not evidence of team approval.
The report therefore does not declare inclusive boundaries, automatic restoration,
or invalidation of a source's previous amendments to be new legal rules.

## Minimal synthetic input vocabulary

All new scenarios are **synthetic test inputs**. They are not asserted to be
actual legal events or newly discovered graph edges.

The existing `member_b_temporal_scopes.json` fixture supplies unchanged real IDs,
metadata records, source chunk IDs and two distinct source-text strings. Tests
deliberately alter dates, target scopes, event combinations and edge arrangements.

| Alias | Reused document ID |
|---|---|
| A | `80556ef0-8570-11f1-8b77-4f3fd10418c3` |
| B | `b6891890-84ae-11f1-87e3-9b1f015b5a92` |
| C | `5809dfa0-6de0-11f1-9036-3bddcf58c6b4` |

Default synthetic metadata: start `2026-01-01`, end `2027-01-01` for all three.
Default query: `2026-08-01`. Early event: `2026-06-01`. Later event: `2026-07-01`.
Article 5/6 and Paragraph 1 of Article 5 are explicitly synthetic hierarchy paths.

| Alias | Fixture value |
|---|---|
| S1 / text_one | A's `000002_4e8c9f835228` chunk and its table content |
| S2 / text_two | A's `000001_3d4c04061a14` chunk and its clause content |
| SC | C's `000001_6abd15927f0d` chunk ID |

An ordinary synthetic amendment has action `SUA_DOI_BO_SUNG`, Article 5 scope,
`effective_from=2026-06-01`, `effective_to=None`, `new_text=text_one`, and `[S1]`.
Changes are validated through real Pydantic contracts. The helper does not bypass
validation using `model_copy(update=...)`. Text is reused as opaque input to test
selection, not interpreted as a real amendment of the synthetic Article 5.

As in existing temporal tests, the retrieval context contains fixture-derived
documents and an empty chunk list; the engine consumes a supplied extraction.
These tests do not establish extraction grounding or source-text verification.

## Classification by requested scenario

| Scenario | Classification | Actual behavior | Specification-backed expectation / decision needed |
|---|---|---|---|
| 1. Partial amendment, then whole replacement | **Issue reproduced** | B is fully superseded, but Article 5 remains current with an open end date. | After the query is well past full replacement, current scope output must not claim an unbounded effective version. Omit it or close its historical interval; the test does not prescribe boundary inclusivity. |
| 1b. Same events, metadata already ended before query | **Issue not reproduced** in this variant | B is fully superseded and no hierarchy result is emitted. | Known-ended metadata must not expose a current article. This control passes; it does not repair scenario 1. |
| 2. Same date, scope, action; different text | **Issue reproduced** | No conflict, B partly superseded, one current text wins. | Contradictory evidence must be reported with provenance and unknown status, not arbitrarily selected. No winner/precedence is invented. |
| 3. Reverse event list and branch order | **Issue reproduced** | Effective text changes; B's status stays partly superseded. | Business values cannot depend on storage/input order alone. Irrelevant output/source-ID ordering is normalized before comparison. |
| 4. Incomplete amendment, then different-scope valid event | **Issue reproduced** for both missing text and missing source IDs | The later valid event overwrites unknown; no explanatory report remains. | Insufficient evidence for Article 5 must stay represented as uncertainty and retain an explanation/provenance where available. |
| 5a. C affects A, A affects B | **Issue not reproduced** for target routing | C's replacement targets A; B retains A's amendment. | Parent-target routing is correct. This result must not be reinterpreted as an approved legal restoration rule. |
| 5b. Is A's validity considered? | **Policy clarification required** | Source expiry before/after the amendment, or a source not yet started, does not gate its supplied effect on B. | Decide which source authority/date conditions must be checked. Source expiry after an amendment does not automatically establish reversal. |
| 6a. Event starts before target | **Policy clarification required** | Contracts accept it; queried after both dates, B is partly superseded with a scope starting before B's start. | Decide treatment of prospective/pre-start amendments and validity interval reporting. Do not assume every such amendment is legally forbidden or silently clamp dates. |
| 6b. Document end precedes start | **Issue reproduced**: validation/uncertainty gap | Contracts accept it and engine reports definitive full expiry without explanation. | If accepted as input, contradictory metadata should not establish a definitive conclusion under the design's uncertainty fallback. Rejecting at validation versus reporting unknown requires an explicit validation policy. |
| 6c. Event end precedes its own start | **Policy clarification required**; characterized | Contracts accept it; engine reports unknown under generic unsupported end-date policy. | Decide cross-field validation. There is currently no specific invalid-interval diagnosis. |
| 7. Article and contained paragraph, different actions | **Policy clarification required**; exact-match limitation observed | Only identical JSON scopes are compared. Here only the unsupported paragraph action is reported; Article 5 still has a current hierarchy result. | Define hierarchy containment and compatibility rules. Different actions on overlapping scopes do not by themselves establish a legal winner or universal conflict. |
| 8. Exact boundaries, no end, bounded event | **Policy clarification required** | Exact document start/end and event start return unknown. A start without end stays unknown. A bounded suspension returns unknown before, on and after its end date. | Establish inclusivity, open-ended baseline semantics, bounded action rules and restoration evidence. Current conservative results are characterized, not approved as final policy. |

### Existing coverage preserved

Before this change the eleven temporal methods already covered before-start
baseline, missing document start, informational/empty-change trees, a future
replacement, a later active replacement, missing event start, competing different
actions at an identical scope/date, a partial amendment, an unbounded suspension
scenario, missing amendment scope, exact duplicate amendment input, service
delegation and agent tool guards. Some of those are subcases of one method.

Those existing tests still pass. They did not cover the seven failing conditions
added here. In particular, duplicate identical text is not contradictory text,
and a single active amendment does not exercise later whole-document replacement.

## Reproductions and actual fields

### R1 — stale hierarchy after whole replacement

Minimal events to B:

```text
2026-06-01: A amends Article 5 using text_one / S1
2026-07-01: C replaces all B using SC
query:     2026-08-01
```

Actual:

```text
document_results[B].status = HET_HIEU_LUC_TOAN_BO
hierarchy_results[B, Article 5].status = CON_HIEU_LUC
hierarchy_results[B, Article 5].valid_from = 2026-06-01
hierarchy_results[B, Article 5].valid_to = None
```

The replacement branch changes the document status without reconciling prior
entries in `hierarchy_results_by_scope`.

Control: setting B's metadata end to `2026-07-15` gives full expiry and no hierarchy
rows, because the baseline full-expiry state prevents the earlier partial branch
from appending a row. Therefore the query's final metadata state influences whether
the stale row is observable; absence of a failure in this control is not general
timeline correctness.

Failing method: `test_later_whole_replacement_cannot_leave_open_current_article`.

### R2 / R3 — contradictory text and input order

Two amendments target B Article 5 on `2026-06-01` with the same action; one supplies
text_one/S1, the other text_two/S2.

Actual outputs collected from the engine:

| Input arrangement | Effective text | B status | Conflicts |
|---|---|---|---|
| One node's events: first, second | text_two | HET_HIEU_LUC_MOT_PHAN | empty |
| One node's events: second, first | text_one | HET_HIEU_LUC_MOT_PHAN | empty |
| Root branches: first, second | text_one | HET_HIEU_LUC_MOT_PHAN | empty |
| Root branches: second, first | text_two | HET_HIEU_LUC_MOT_PHAN | empty |

Both source IDs appear in the hierarchy's provenance despite selecting one text.
The comparison ignores source-ID and output-record ordering; effective text is
still different. Sorting dates is stable, so equal dates preserve collection
order. The stack collects branches in reverse order; the hierarchy assignment
keeps the last processed value. The conflict check counts distinct actions, so
identical actions with different text are not identified as contradictory.

Control: when the second event starts on a distinct later date, reversing the
input produces equal business values and the later text/start date. The issue is
not failure to sort distinct dates.

Failing methods:

- `test_same_date_scope_action_with_different_text_reports_conflict`
- `test_reversing_equal_date_events_cannot_select_different_text`
- `test_reordering_equal_date_branches_cannot_select_different_text`

### R4 — uncertainty disappears

Minimal events to B:

```text
2026-06-01: Article 5 amendment, new_text=None OR source_chunk_ids=[]
2026-07-01: valid amendment of Article 6
query:     2026-08-01
```

Actual in both variants:

```text
document_results[B].status = HET_HIEU_LUC_MOT_PHAN
hierarchy_results contains only current Article 6
conflicts = []
missing_effective_dates = []
```

The invalid supported-branch check assigns unknown and continues, but does not
set the persistent uncertainty flag or add an explanatory report. The next event
overwrites the local status. A scope-specific unknown result or the conservative
document fallback must preserve the unresolved Article 5 evidence.

Control: an undated event followed by the valid Article 6 event does retain unknown
and a `MissingEffectiveDate` report because `undated_events` is checked at the end.

Failing methods:

- `test_missing_new_text_is_not_overwritten_by_later_other_scope`
- `test_missing_source_ids_are_not_overwritten_by_later_other_scope`

### R6 — contradictory metadata yields a definitive answer

Minimal document input: B starts `2026-07-01`, ends `2026-06-01`, no events; query
`2026-08-01`. The actual `DocumentMetadata` and enclosing request constructors accept
it. The engine reports `HET_HIEU_LUC_TOAN_BO`, with no conflict/missing-date report.

`DocumentMetadata` has typed dates but no cross-field ordering validator. The
baseline checks the query against the start and end independently. The failing
test preserves the accepted-input path and expects the specification's unknown
fallback rather than declaring a legal meaning for an impossible baseline interval.

Failing method: `test_document_end_before_start_is_not_a_definitive_expiry`.

## Characterizations and decisions needed

### Nested targeting and source authority

Synthetic tree:

```text
B
└── A: amend B Article 5 from 2026-06-01
    └── C: replace A entirely from 2026-07-01
```

Actual at `2026-08-01`: A is fully superseded; B is partly superseded; B's Article 5
retains S1. C's event did not accidentally replace B. This is a passing routing
control. Keeping B's earlier amendment is characterized, not declared universally
correct or incorrect.

Separate controls set A's end to `2026-05-01` (before the amendment) and `2026-07-01`
(after it). A is fully expired in both outputs; B still receives the same amendment
without a conflict report. Another sets A's start to `2026-09-01`; A is not yet
effective at the query while B still receives its amendment. The implementation
evaluates source records as separate documents but does not use those statuses
or event-time authority to gate their effects on targets.

Decide the evidence and time point at which source authority matters. Do not
implement automatic undo merely because a source later loses validity.

### Pre-target event dates

An Article 5 amendment starts `2026-06-01`, B starts `2026-07-01`, query is
`2026-08-01`. Contracts accept it. Actual B status is partial; the scope's
`valid_from=2026-06-01`, text is text_one, and conflicts are empty. This requires
a policy for prospective changes and reporting intervals. The characterization
does not prescribe forbidden-before-start behavior or date clamping.

### Overlap versus exact scope

On the same date, amend Article 5 and suspend Paragraph 1 of Article 5.
Actual B status is unknown, but the only report contains Paragraph 1 and S2 with
an unsupported-action/scope/end-date reason. Article 5 still has `CON_HIEU_LUC`
and `valid_to=None`, citing only S1. No report connects both pieces of evidence.

A control with both actions targeting identical Article 5 JSON produces one
different-actions conflict containing S1 and S2 and emits no hierarchy row.
The engine has exact-key grouping, not ancestor/descendant overlap analysis.
Whether the overlapping combination should coexist, split scopes or conflict
needs a compatibility policy; no new precedence was encoded in a regression.

### Boundaries and finite intervals

| Input | Query | Actual fields |
|---|---|---|
| No events, normal metadata | Exactly document start or end | B unknown; no hierarchy/conflict/missing-date records |
| Partial amendment or whole replacement | Exactly event start | B unknown; no hierarchy/conflict/missing-date records |
| Document start present, end absent | After start | B unknown; no conflict/missing-date records |
| Suspension starts June 1, ends July 1 | June 30, July 1, July 2 | B unknown each time; one unsupported end-date report retaining event sources; no hierarchy rows |
| Suspension starts July 1, ends June 1 | August 1 | Contracts accept reversed event dates; same generic unsupported end-date report |

Finite events are not applied or restored by this engine. Before/on/after expiry
all use its fallback. That is an intentional implementation limitation pending
action/restoration policy, not evidence for a particular legal interval convention.

## Actual execution results

All runs used the existing `vnlegalagent-import:gpu-cu128` image and a read-only
bind mount of the integration checkout. `python -B` prevented bytecode writes.

### 1. Baseline temporal suite, before adding tests

```powershell
docker run --rm --mount "type=bind,source=C:\DACN\VNLegalAgent-integration,target=/app,readonly" --workdir /app --env PYTHONPATH=/app/src vnlegalagent-import:gpu-cu128 python -B -m unittest discover -s tests/unit/reasoning/temporal -t . -v
```

Actual: **11 tests, OK**, 0.111s, exit 0.

The first sandboxed Docker attempt failed to access the daemon pipe. An approved
retry executed successfully. That permission failure was environment setup, not
a temporal/test failure.

### 2. First draft of the new tests

Actual: **32 tests, 9 assertion failures, zero errors**, 0.324s, exit 1.
Two draft assertions prescribed unknown/joint conflict for pre-target dates and
overlapping scopes. On reviewing the specification, those were narrowed to
explicit characterizations because those legal policies are not established.
The initial nine-failure count is not represented as nine confirmed production
defects. This was an expectation-design correction, not an import/setup fix.

### 3. Final temporal suite

Same temporal command above. Actual: **32 tests, 7 assertion failures, zero errors**,
0.308s, exit 1. Thus **25 passed**, including all eleven pre-existing temporal
methods and fourteen new controls/characterizations.

### 4. Repository unit suite, after the temporal run

```powershell
docker run --rm --mount "type=bind,source=C:\DACN\VNLegalAgent-integration,target=/app,readonly" --workdir /app --env PYTHONPATH=/app/src vnlegalagent-import:gpu-cu128 python -B -m unittest discover -s tests/unit -t .
```

Actual: **348 tests, the same 7 assertion failures, zero errors**, 6.046s, exit 1.
Thus **341 passed**. No additional failures outside the new temporal regression
methods appeared. Existing scripted-agent warning messages were printed by
passing negative/fallback tests; they did not add test errors.

An additional read-only observation run collected the compact actual outputs for
equal-date order changes, missing text/IDs and overlap above; exit 0.

### 5. Repository and file checks

- `git diff --check`: exit 0, no whitespace errors in tracked changes.
- Native Python `ast.parse` of the new test module: exit 0.
- Separate trailing-whitespace check of the untracked new test module: no bad
  lines, exit 0. This matters because plain `git diff --check` does not inspect
  untracked files.
- Final SHA-256 of `rules.py`: identical to the captured original hash below.
- Final tracked diff lists only the same three pre-existing relationship files.

## Files and production preservation

Added:

1. `tests/unit/reasoning/temporal/test_regressions.py`
2. `docs/temporal-regression-review.md` — this report

No existing test, fixture, contract or production file was changed by this task.
The report and new tests are untracked and unstaged; no commit or push was made.

Original `rules.py` SHA-256, captured before adding tests:

```text
AF385E6ADEF73656C15408B38A7AEED0DB965D15EF05BA07BAE5D153CEAD5D28
```

The seven failing regression methods are deliberately preserved to reproduce
the current issues. Production fixes, policy changes, and any change to CI's
treatment of these failures were outside this request.
