# Member B — Implementation and Handoff

## Status

Implemented and tested the relationship adapter, evidence fusion, agent
guards, and an initial deterministic temporal engine.

This is a component checkpoint. Full temporal coverage and end-to-end
application behavior are not yet verified.

## Implemented

### Relationship retrieval

- Incoming Neo4j traversal with configurable types and depth.
- Independent roots and branches.
- Metadata and edge-property preservation.
- Cycle termination while retaining the repeated terminal node.
- Parallel relationship types between the same documents.
- Acceptance of all 15 relationship enum values.
- Managed asynchronous Neo4j driver lifecycle.
- Agent rejects responses without a successful graph-tool call.
- Agent rejects responses that modify or discard collected tool results.

### Evidence fusion

- Deduplicates documents and chunks by their IDs.
- Retains the highest semantic score per official chunk.
- Does not create content from semantic candidates.
- Recursively merges relationship branches.
- Preserves distinct relationship types.
- Rejects conflicting official records and relationship properties.
- Fills compatible missing relationship metadata.
- Agent requires its deterministic tool and preserves its result.

### Temporal reasoning

- Evaluates every document in the supplied retrieval context.
- Checks baseline dates without interpreting current status labels historically.
- Collects changes against their parent target document.
- Processes dated events chronologically.
- Supports whole-document replacement, scoped amendment, and whole-document
  suspension in the tested scenarios.
- Preserves amended text, hierarchy, dates, and applied source IDs.
- Produces one current result per document/hierarchy key.
- Reports missing event start dates with source IDs.
- Reports competing actions sharing an exact scope and start date.
- Returns unknown for unsupported action/scope/end-date combinations.
- Agent requires the rule engine and preserves its exact result.

## Test evidence

Commands were executed by the project owner using
`vnlegalagent-import:gpu-cu128`.

| Suite | Latest reported result |
|---|---|
| Relationship unit tests | 13 passed |
| Fusion unit tests | 11 passed |
| Temporal unit tests | 11 passed |
| Combined Member B unit suite | 35 passed in 0.402s |
| Isolated Neo4j integration | 2 passed, reported earlier |

The integration tests checked incoming traversal, metadata, filtering,
and exclusion of outgoing edges from incoming children.

Agent unit tests patch the shared runtime. They do not demonstrate actual
model behavior or shared runtime enforcement.

## Fixture provenance

Source datasets:

- `data/export/metadata.json`
- `data/cleaned/relationships.parquet`
- `data/processed/document_chunks.json`
- PostgreSQL snapshot for `member_b_document_evidence.json`

Fixtures under `tests/fixtures/`:

- `member_b_metadata.json`
- `member_b_relationships.json`
- `member_b_chunks.json`
- `member_b_document_evidence.json`
- `member_b_cycle.json`
- `member_b_parallel_edges.json`
- `member_b_relationship_types.json`
- `member_b_shared_branch.json`
- `member_b_temporal_source_candidates.json`
- `member_b_temporal_replacement.json`
- `member_b_temporal_scopes.json`

Extraction expectations, semantic scores, confidence values, and deliberately
incomplete or contradictory inputs are test-derived data, not additional
source facts.

No real dataset examples were found for BO_SUNG or CONG_BO relationships.
Their enum acceptance is tested.

## Remaining temporal implementation issues

- Reconcile hierarchy results after later whole-document suspension,
  replacement, or uncertainty. Earlier hierarchy output can currently
  remain marked effective while the document result changes.
- Expand conflict detection beyond different actions sharing an identical
  start date and exact hierarchy.
- Verify distinct sequential amendments and overlapping hierarchy scopes;
  the duplicate-amendment test alone does not establish this behavior.
- Conditional suspension endings are not represented explicitly by the
  current change contract. A missing end date must not be interpreted as
  proof of indefinite suspension.
- Additional action and expiry combinations currently return unknown
  rather than applying a complete action policy.

## Decisions and integration required

### With A

- Confirm `has_relationship` semantics and eligible retrieval roots.
- Integrate authoritative document/chunk retrieval and semantic rehydration.
- Supply affecting-document evidence through pair-scoped keyword search.

### With C / the team

- Agree start/end boundary rules, action precedence, and suspension restoration.
- Review representation of conditional endings and whole-document provenance.
- Verify actual model/tool execution, allow-lists, and runtime error handling.
- Integrate change extraction, LangGraph routing, and answer generation.
- Accept the three typed Member B boundaries:
  - RelationshipRetrievalRequest → LegalRelationships
  - EvidenceFusionRequest → RetrievalContext
  - TemporalValidityRequest → ValidityDecision

## Data consistency note

The development Neo4j database previously contained more relationships than
the current source export. MERGE imports do not remove obsolete edges.
Use the isolated integration database for repeatable adapter tests.

## Completion criteria

Resolve the remaining temporal issues, agree the policy decisions, rerun
the affected tests and combined suite, and obtain C's handoff acceptance.
Full application verification remains a separate integration milestone.