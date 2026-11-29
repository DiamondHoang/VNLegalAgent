"""Replace synthetic cases with reproducible hard cases mined read-only from real Neo4j.

Run from backend: python scripts/agents/replace_synthetic_relationship_cases.py
Only the 94 synthetic JSONL records are replaced; existing real records stay byte-identical.
No database writes or graph fixture loading. Gold is independently traversed from DB edges.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime

from _common import DATASET_DIR
from neo4j import AsyncGraphDatabase
from test_legal_relationship_retrieval import VI2ENUM, read_snapshot, reference_bfs

from vnlegalagent.config import Settings


def bounded_bfs(inc, out, root, direction, types, depth=5, cap=800):
    """Reject oversized candidates early; never publish a truncated gold graph."""
    allowed = set(types)
    seen, frontier = {root}, [root]
    for _ in range(depth):
        following = []
        for node in frontier:
            candidates = (
                inc.get(node, [])
                if direction == "in"
                else out.get(node, [])
                if direction == "out"
                else inc.get(node, []) + out.get(node, [])
            )
            for a, b, tp in candidates:
                if tp not in allowed:
                    continue
                other = a if node == b else b
                if other not in seen:
                    seen.add(other)
                    following.append(other)
                    if len(seen) > cap:
                        return None
        frontier = following
    return reference_bfs(inc, out, root, direction, types, depth)


async def main():
    settings = Settings()
    path = DATASET_DIR / "legal_relationship_retrieval.jsonl"
    original_bytes = path.read_bytes()
    lines = original_bytes.splitlines(keepends=True)
    rows = [json.loads(line) for line in lines if line.strip()]
    synthetic = [r for r in rows if r["source"] == "synthetic"]
    if not synthetic:
        print("No synthetic cases remain; dataset unchanged.")
        return
    if len(rows) != 240 or len(synthetic) != 94:
        raise RuntimeError("Expected 240 cases with exactly 94 synthetic records")
    existing_roots = {r["root"] for r in rows if r["source"] == "real"}
    async with AsyncGraphDatabase.driver(
        settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password.get_secret_value())
    ) as driver:
        await driver.verify_connectivity()
        nodes, edges, (inc, out) = await read_snapshot(driver)
        metadata, _, _ = await driver.execute_query(
            "MATCH (d:Document) RETURN d.id AS id, d.so_ky_hieu AS number, d.ten AS title",
            routing_="r",
        )
        labels = {r["id"]: r["number"] or r["title"] or r["id"] for r in metadata}

    fingerprint = hashlib.sha256(json.dumps([sorted(nodes), edges]).encode()).hexdigest()
    weak = {label for label, kind in VI2ENUM.items() if kind.value in ("CAN_CU", "DAN_CHIEU")}
    strong = sorted(set(VI2ENUM) - weak)
    all_types = sorted(VI2ENUM)
    # Inspect connected roots, including low-degree roots that may lead to long chains.
    roots = sorted(nodes - existing_roots)
    pools = {
        name: []
        for name in (
            "deep_incoming",
            "deep_outgoing",
            "branching",
            "mixed_direction",
            "deep_references",
        )
    }
    for root in roots:
        for direction, types in (
            ("in", strong),
            ("out", strong),
            ("both", strong),
            ("in", all_types),
        ):
            result = bounded_bfs(inc, out, root, direction, types)
            if result is None:
                continue
            depths, found = result
            reached = max(depths.values())
            if reached < 3 or len(found) < 8:
                continue
            levels = Counter(depths.values())
            kinds = len({tp for _, _, tp in found})
            cross_edges = len(found) - (len(depths) - 1)
            deep_weak = sum(tp in weak and min(depths[a], depths[b]) >= 1 for a, b, tp in found)
            features = dict(
                depth=reached,
                nodes=len(depths),
                edges=len(found),
                relation_types=kinds,
                widest_level=max(levels.values()),
                cross_edges=cross_edges,
                deep_reference_edges=deep_weak,
            )
            score = (reached, kinds, min(cross_edges, 40), min(len(found), 150), root)
            item = (score, root, direction, types, depths, found, features)
            if types == all_types:
                if deep_weak:
                    pools["deep_references"].append(item)
            elif direction == "both":
                if kinds >= 2 and cross_edges > 0:
                    pools["mixed_direction"].append(item)
            else:
                pools["deep_incoming" if direction == "in" else "deep_outgoing"].append(item)
                if max(levels.values()) >= 4 and kinds >= 2:
                    pools["branching"].append(item)

    # The actual corpus has no qualifying deep strong-only one-way chains.
    # Do not manufacture them: use observed mixed-direction and deep reference graphs.
    quotas = {"deep_references": 24, "mixed_direction": 70}
    print(json.dumps({"candidate_counts": {k: len(v) for k, v in pools.items()}}), flush=True)
    chosen, used = [], set(existing_roots)
    # Round-robin selection prevents one category from consuming all shared roots.
    ranked = {k: sorted(v, reverse=True) for k, v in pools.items()}
    counts = Counter()
    while len(chosen) < 94:
        progress = False
        for category, quota in quotas.items():
            if counts[category] >= quota:
                continue
            while ranked[category] and ranked[category][0][1] in used:
                ranked[category].pop(0)
            if not ranked[category]:
                raise RuntimeError(
                    f"Not enough distinct real roots for {category}; no dataset written"
                )
            item = ranked[category].pop(0)
            chosen.append((category, item))
            used.add(item[1])
            counts[category] += 1
            progress = True
        if not progress:
            raise RuntimeError("Unable to fill quotas; no dataset written")

    timestamp = datetime.now(UTC).isoformat()
    replacements = []
    for i, (category, (_, root, direction, types, depths, found, features)) in enumerate(chosen, 1):
        replacements.append(
            dict(
                case_id=f"rel-real-hard-{category}-{i:03d}",
                tier="rat_kho",
                topology=category,
                source="real",
                root=root,
                direction=direction,
                relation_types=types,
                max_depth=5,
                max_nodes=len(depths),
                tags=["live_neo4j", "hard_mined", category],
                question=(
                    f"Tìm đầy đủ các văn bản {'tác động đến' if direction == 'in' else 'có quan hệ hai chiều với'} "
                    f"văn bản {labels[root]} trong phạm vi 5 tầng, theo các loại quan hệ: {', '.join(types)}."
                ),
                difficulty_features=features,
                provenance=dict(
                    source="configured_neo4j_verified_edges",
                    snapshot_sha256=fingerprint,
                    generated_at_utc=timestamp,
                    document_number_or_title=labels[root],
                ),
                gold=dict(
                    nodes=[dict(id=k, depth=v) for k, v in sorted(depths.items())],
                    edges=sorted(found),
                    truncated=False,
                    order_dependent=False,
                    n_nodes=len(depths),
                    n_edges=len(found),
                    max_depth_reached=max(depths.values()),
                ),
                shape=category,
            )
        )
    it = iter(replacements)
    output = b"".join(
        (json.dumps(next(it), ensure_ascii=False) + "\n").encode("utf-8")
        if json.loads(line)["source"] == "synthetic"
        else line
        for line in lines
        if line.strip()
    )
    final = [json.loads(line) for line in output.splitlines()]
    assert len(final) == 240 and all(r["source"] == "real" for r in final)
    assert len({r["case_id"] for r in final}) == 240
    assert len({r["root"] for r in replacements}) == 94
    assert path.read_bytes() == original_bytes, "Dataset changed while mining; refusing overwrite"
    path.write_bytes(output)
    print(
        json.dumps(
            dict(
                replaced=94,
                total=240,
                categories=counts,
                min_depth=min(r["difficulty_features"]["depth"] for r in replacements),
                max_nodes=max(r["difficulty_features"]["nodes"] for r in replacements),
                snapshot_sha256=fingerprint,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
