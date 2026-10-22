"""Deterministic temporal validity rules.

Every document is evaluated from its metadata at the requested date. Entries in
a node's ``changes`` list add temporal events; an empty list adds no event but
does not skip validity evaluation for that document.
"""

import json

from vnlegalagent.contracts import (
    TemporalValidityRequest,
    ValidityDecision,
    ValidityStatus,
    DocumentValidityResult,
    ChangeAction,
    RelationshipCategory,
    MissingEffectiveDate,
    ValidityConflict,
    HierarchyValidityResult,
)


def evaluate_validity_rules(request: TemporalValidityRequest) -> ValidityDecision:
    events_by_target = {}
    
    pending = [
        (tree.document_id, node)
        for tree in request.document_changes.document_change_trees
        for node in tree.affected_by
    ]

    while pending:
        target_id, node = pending.pop()

        #The child is the affecting source; its parent is the target
        for change in node.changes:
            if (
                not node.changes_document
                or node.category != RelationshipCategory.LEGAL_EFFECT
            ): 
                raise ValueError(
                    "Informational relationship contains change events"
                )

            events_by_target.setdefault(target_id, []).append(change)

        pending.extend(
            (node.document_id, child)
            for child in node.affected_by
        )
        
    document_results = []
    hierarchy_results_by_scope = {}
    as_of = request.as_of_date
    missing_effective_dates = []
    conflicts = []

    for document in request.retrieval_context.documents:
        start = document.ngay_co_hieu_luc
        end = document.ngay_het_hieu_luc
        status = ValidityStatus.KHONG_XAC_DINH

        #Strict comparisons avoid assuming boundary-day policy
        if start is not None:
            if as_of < start:
                status = ValidityStatus.CHUA_CO_HIEU_LUC
            elif as_of > start and end is not None:
                if as_of < end:
                    status = ValidityStatus.CON_HIEU_LUC
                elif as_of > end:
                    status = ValidityStatus.HET_HIEU_LUC_TOAN_BO
        events = events_by_target.get(document.id, [])

        undated_events = [
            event for event in events
            if event.effective_from is None
        ]

        for event in undated_events:
            missing_effective_dates.append(
                MissingEffectiveDate(
                    doc_id=document.id,
                    source_chunk_ids=list(event.source_chunk_ids),
                    missing_fields=["effective_from"],
                    reason=(
                        "The change cannot be ordered without "
                        "an effective start date."
                    ),
                )
            )

        events = [
            event for event in events
            if event.effective_from is not None
        ]

        def event_scope(event):
            return(
                event.effective_from,
                json.dumps(event.target_hierarchy_path, sort_keys=True)
            )

        groups = {}
        for event in events:
            if event.effective_from <= as_of:
                groups.setdefault(event_scope(event), []).append(event)

        conflicting_scopes = set()

        for scope, group in groups.items():
            if len({event.action for event in group}) <= 1:
                continue

            conflicting_scopes.add(scope)
            source_ids = list(dict.fromkeys(
                chunk_id
                for event in group
                for chunk_id in event.source_chunk_ids
            ))

            conflicts.append(
                ValidityConflict(
                    doc_id=document.id,
                    hierarchy_path=group[0].target_hierarchy_path,
                    source_chunk_ids=source_ids,
                    reason=(
                        "Different actions share an effective date and "
                        "target scope; no precedence has been established."
                    ),
                )
            )

        unresolved_event = False

        for event in sorted(events, key=lambda item: item.effective_from):
            if as_of < event.effective_from:
                continue

            if event_scope(event) in conflicting_scopes:
                continue

            if(
                event.action == ChangeAction.SUA_DOI_BO_SUNG
                and event.target_hierarchy_path is not None
                and event.effective_to is None
            ):
                if (
                    as_of == event.effective_from
                    or start is None
                    or as_of <= start
                    or not event.source_chunk_ids
                    or event.new_text is None
                ):
                    status = ValidityStatus.KHONG_XAC_DINH
                    continue

                if status != ValidityStatus.HET_HIEU_LUC_TOAN_BO:
                    status = ValidityStatus.HET_HIEU_LUC_MOT_PHAN
                    scope_key = (
                        document.id,
                        json.dumps(
                            event.target_hierarchy_path,
                            sort_keys=True,
                        ),
                    )
                    previous = hierarchy_results_by_scope.get(scope_key)
                    source_ids = list(dict.fromkeys(
                        (
                            previous.applied_source_chunk_ids
                            if previous is not None else []
                        )
                        + list(event.source_chunk_ids)
                    ))

                    hierarchy_results_by_scope[scope_key] = (
                        HierarchyValidityResult(
                            doc_id=document.id,
                            hierarchy_path=event.target_hierarchy_path,
                            status=ValidityStatus.CON_HIEU_LUC,
                            effective_text=event.new_text,
                            valid_from=event.effective_from,
                            valid_to=None,
                            applied_source_chunk_ids=source_ids,
                        )
                    )
                continue

            if(
                event.action == ChangeAction.TAM_NGUNG_HIEU_LUC
                and event.target_hierarchy_path is None
                and event.effective_to is None
            ):
                if(
                    as_of == event.effective_from
                    or start is None
                    or as_of <= start
                    or not event.source_chunk_ids
                ):
                    status = ValidityStatus.KHONG_XAC_DINH
                else:
                    status = ValidityStatus.TAM_NGUNG_HIEU_LUC
                continue

            if(
                event.action != ChangeAction.THAY_THE
                or event.target_hierarchy_path is not None
                or event.effective_to is not None
            ):
                unresolved_event = True
                conflicts.append(
                    ValidityConflict(
                        doc_id=document.id,
                        hierarchy_path=event.target_hierarchy_path,
                        source_chunk_ids=list(event.source_chunk_ids),
                        reason=(
                            "The event requires unsupported action, scope, "
                            "or end-date rules. Its effect cannot be "
                            "determined from the implemented policy"
                        )
                    )
                )
                continue

            if (
                as_of == event.effective_from
                or not event.source_chunk_ids
                or start is None
                or as_of <= start
            ):
                status = ValidityStatus.KHONG_XAC_DINH
            else:
                status = ValidityStatus.HET_HIEU_LUC_TOAN_BO

        if undated_events or conflicting_scopes or unresolved_event:
            status = ValidityStatus.KHONG_XAC_DINH

        document_results.append(
            DocumentValidityResult(
                doc_id=document.id,
                status=status,
            )
        )

    return ValidityDecision(
        as_of_date=as_of,
        document_results=document_results,
        hierarchy_results=list(hierarchy_results_by_scope.values()),
        conflicts=conflicts,
        missing_effective_dates=missing_effective_dates,
    ) 
