"""Read-only evaluation on Neo4j configured in .env (no Docker or fixture graph).
Run: python scripts/agents/test_legal_relationship_retrieval.py
Depths come from LEGAL_RELATIONSHIP_RETRIEVAL_TEST_DEPTHS; full BFS, no document cap.
Only real cases with existing roots are evaluated. Reference depth is the largest test depth.
Gold is independent BFS over verified live DB edges, not fixture gold.
Resume is isolated by database snapshot and application limits.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import DATASET_DIR, AgentTest, run_all
from neo4j import AsyncGraphDatabase

from vnlegalagent.agents.legal_relationship_retrieval.service import retrieve_relationships
from vnlegalagent.config import Settings
from vnlegalagent.contracts.agents import (
    RelationshipRetrievalRequest,
    RelationshipTree,
    RelationshipType,
)
from vnlegalagent.infrastructure.neo4j.store import Neo4jStore

VI2ENUM = {
    "Căn cứ": RelationshipType.CAN_CU,
    "Dẫn chiếu": RelationshipType.DAN_CHIEU,
    "Bãi bỏ": RelationshipType.BAI_BO,
    "Thay thế": RelationshipType.THAY_THE,
    "Sửa đổi, bổ sung": RelationshipType.SUA_DOI_BO_SUNG,
    "Quy định chi tiết, hướng dẫn thi hành": RelationshipType.QUY_DINH_CHI_TIET_HUONG_DAN_THI_HANH,
    "Hướng dẫn áp dụng": RelationshipType.HUONG_DAN_AP_DUNG,
    "Giải thích": RelationshipType.GIAI_THICH,
    "Tạm ngưng hiệu lực": RelationshipType.TAM_NGUNG_HIEU_LUC,
    "Đính chính": RelationshipType.DINH_CHINH,
    "Đình chỉ thi hành": RelationshipType.DINH_CHI_THI_HANH,
    "Hợp nhất": RelationshipType.HOP_NHAT,
    "Bản dịch": RelationshipType.BAN_DICH,
}
ENUM2VI = {v: k for k, v in VI2ENUM.items()}


def flatten(
    tree: RelationshipTree, direction: str
) -> tuple[dict[str, int], set[tuple[str, str, str]]]:
    """Cây agent trả về -> (node: độ sâu nhỏ nhất, tập cạnh (nguồn, đích, loại)). direction 'out': chỉ giữ đường đi ra."""
    nodes: dict[str, int] = {tree.document_id: 0}
    edges: set[tuple[str, str, str]] = set()

    def walk(parent: str, children, depth: int) -> None:
        for n in children:
            if direction == "out" and n.direction != "outgoing":
                continue
            a, b = (parent, n.document_id) if n.direction == "outgoing" else (n.document_id, parent)
            edges.add((a, b, ENUM2VI[n.relationship]))
            if n.document_id not in nodes or depth < nodes[n.document_id]:
                nodes[n.document_id] = depth
            walk(n.document_id, n.affected_by, depth + 1)

    walk(tree.document_id, tree.affected_by, 1)
    return nodes, edges


def reference_bfs(inc, out, root, direction, types, max_depth):
    """BFS tham chiếu không cắt cụt (chỉ để kiểm tra node/cạnh thừa ở câu hub)."""
    ts = set(types)
    dep, ed, fr = {root: 0}, set(), [root]
    for k in range(1, max_depth + 1):
        nx = []
        for u in sorted(fr):
            cand = (
                inc.get(u, [])
                if direction == "in"
                else out.get(u, [])
                if direction == "out"
                else inc.get(u, []) + out.get(u, [])
            )
            for a, b, t in cand:
                v = a if (u == b and a != u) else b
                if t not in ts:
                    continue
                if v not in dep:
                    dep[v] = k
                    nx.append(v)
                ed.add((a, b, t))
        fr = nx
    return dep, ed


def prf(pred: set, gold: set) -> tuple[float, float, float]:
    tp = len(pred & gold)
    p = tp / len(pred) if pred else (1.0 if not gold else 0.0)
    r = tp / len(gold) if gold else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


async def read_snapshot(driver):
    """Read the actual database, independently of the agent's traversal code."""
    records, _, _ = await driver.execute_query("MATCH (d:Document) RETURN d.id AS id", routing_="r")
    nodes = {r["id"] for r in records}
    records, _, _ = await driver.execute_query(
        "MATCH (a:Document)-[e]->(b:Document) "
        "WHERE coalesce(e.verified, true) AND a.id <> b.id "
        "RETURN a.id AS a, b.id AS b, type(e) AS tp",
        routing_="r",
    )
    labels = {k.value: v for k, v in ENUM2VI.items()}
    edges = sorted({(r["a"], r["b"], labels[r["tp"]]) for r in records if r["tp"] in labels})
    inc, out = defaultdict(list), defaultdict(list)
    for a, b, tp in edges:
        inc[b].append((a, b, tp))
        out[a].append((a, b, tp))
    return nodes, edges, (inc, out)


def score_graph(pred_nodes, pred_edges, gold_nodes, gold_edges, *, failed=False):
    precision, recall, f1 = prf(pred_edges, gold_edges)
    return {
        "exact_match": bool(not failed and pred_nodes == gold_nodes and pred_edges == gold_edges),
        "edge_precision": 0.0 if failed else precision,
        "edge_recall": 0.0 if failed else recall,
        "edge_f1": 0.0 if failed else f1,
    }


def summarize(rows, field):
    import math

    latencies = sorted(r["latency_ms"] for r in rows)
    summary = {
        key: round(sum(r[field][key] for r in rows) / len(rows), 4)
        for key in ("edge_precision", "edge_recall", "edge_f1", "exact_match")
    }
    summary["latency_ms_p95"] = latencies[math.ceil(len(latencies) * 0.95) - 1]
    return summary


async def run_mode(mode: str, cases: list[dict], store: Neo4jStore, refs, t: AgentTest) -> dict:
    depth = int(mode.removeprefix("depth_"))
    reference_depth = max(t.settings.legal_relationship_retrieval_test_depths)
    rows = []
    for case in cases:
        if case["case_id"] in t.prev:
            rows.append(t.prev[case["case_id"]])
            continue
        request = RelationshipRetrievalRequest(
            document_ids=[case["root"]],
            relationship_types=[VI2ENUM[label] for label in case["relation_types"]],
            max_depth=depth,
            include_outgoing=case["direction"] in ("out", "both"),
        )
        started = time.perf_counter()
        error = None
        try:
            result = await asyncio.wait_for(
                retrieve_relationships(request, store, max_depth_limit=depth, full_traversal=True),
                timeout=120,
            )
            pred_nodes, pred_edges = flatten(result.relationships.documents[0], case["direction"])
        except Exception as exc:
            pred_nodes, pred_edges = {}, set()
            error = f"{type(exc).__name__}: {str(exc)[:160]}"
        latency = int((time.perf_counter() - started) * 1000)
        row = {
            "case_id": case["case_id"],
            "source": case["source"],
            "depth": depth,
            "error": error,
            "latency_ms": latency,
            "pred_node_depths": pred_nodes,
            "pred_edge_set": sorted(pred_edges),
        }
        for name, gold_depth in (
            ("algorithm_accuracy", depth),
            ("coverage_at_reference_depth", reference_depth),
        ):
            gold_nodes, gold_edges = reference_bfs(
                *refs, case["root"], case["direction"], case["relation_types"], gold_depth
            )
            row[name] = score_graph(
                pred_nodes, pred_edges, gold_nodes, gold_edges, failed=error is not None
            )
        rows.append(row)
        t.write_case(row)
    return {
        "summary": {
            name: summarize(rows, name)
            for name in ("algorithm_accuracy", "coverage_at_reference_depth")
        },
        "cases": rows,
    }


async def main(mode: str):
    import hashlib

    settings = Settings()
    depths = settings.legal_relationship_retrieval_test_depths
    reference_depth = max(depths)
    driver = AsyncGraphDatabase.driver(
        settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password.get_secret_value())
    )
    try:
        await driver.verify_connectivity()
        nodes, edges, refs = await read_snapshot(driver)
        fingerprint = hashlib.sha256(json.dumps([sorted(nodes), edges]).encode()).hexdigest()
        dataset_fingerprint = hashlib.sha256(
            (DATASET_DIR / "legal_relationship_retrieval.jsonl").read_bytes()
        ).hexdigest()
        identity = hashlib.sha256(
            json.dumps(
                [
                    settings.neo4j_uri,
                    fingerprint,
                    dataset_fingerprint,
                    settings.limits.model_dump(),
                    "five_metrics_same_depth_v3",
                    depths,
                ]
            ).encode()
        ).hexdigest()[:16]
        t = AgentTest(
            "legal_relationship_retrieval",
            uses_llm=False,
            dataset_ext="jsonl",
            key="case_id",
            variant=f"neo4j_live/{identity}/{mode}",
            settings=settings,
        )
        t.knobs = {
            "max_depth": int(mode.removeprefix("depth_")),
            "traversal": "full_bfs",
            "reference_depth": reference_depth,
            "data_source": "configured_neo4j_read_only",
            "snapshot_sha256": fingerprint,
            "database_nodes": len(nodes),
            "database_edges": len(edges),
            "dataset_sha256": dataset_fingerprint,
            "app_max_depth": settings.limits.max_relationship_depth,
            "relationship_max_documents": None,
            "gold_source": "independent_bfs_on_live_database_edges",
        }
        all_cases = t.load_cases()
        cases, missing = [], []
        for original in all_cases:
            if original["source"] != "real":
                continue
            if original["root"] not in nodes:
                missing.append(original["case_id"])
                continue
            cases.append(original)
        if not cases:
            raise RuntimeError(
                "No eligible real cases in configured Neo4j; check roots and node budgets"
            )
        t.log(
            f"Read-only Neo4j: {len(nodes)} nodes, {len(edges)} edges; {len(cases)} eligible cases"
        )
        store = Neo4jStore(driver)
        result = await run_mode(mode, cases, store, refs, t)
        summary: dict[str, Any] = {
            **result["summary"],
            "dataset": {
                "total_cases": len(all_cases),
                "evaluated": len(cases),
                "synthetic_excluded": sum(c["source"] != "real" for c in all_cases),
                "missing_roots": missing,
            },
        }
        t.finish(summary, result["cases"])
        return t
    finally:
        await driver.close()


if __name__ == "__main__":
    asyncio.run(
        run_all(
            "legal_relationship_retrieval",
            [f"depth_{depth}" for depth in Settings().legal_relationship_retrieval_test_depths],
            main,
        )
    )
