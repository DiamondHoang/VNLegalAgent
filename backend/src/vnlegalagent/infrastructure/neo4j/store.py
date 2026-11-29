from __future__ import annotations

import logging
from typing import Any

from neo4j import AsyncDriver

from vnlegalagent.contracts.agents import (
    DocumentMetadata,
    RelationshipCategory,
    RelationshipDocumentMetadata,
    RelationshipNode,
    RelationshipTree,
    RelationshipType,
)
from vnlegalagent.contracts.relationships import LEGAL_EFFECT_RELATIONSHIPS, WEAK_RELATIONSHIPS

# Truy vấn liệt kê cả loại quan hệ chưa có trong DB (vd. BO_SUNG): Neo4j cảnh báo mỗi lần gọi, chỉ gây nhiễu log.
logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)

LEGAL_EFFECT = set(LEGAL_EFFECT_RELATIONSHIPS)  # nguồn: contracts/relationships.py
_NAMES = {t: t.value.replace("_", " ").capitalize() for t in RelationshipType}
_NAMES[RelationshipType.SUA_DOI_BO_SUNG] = "Sửa đổi, bổ sung"
_NAMES[RelationshipType.DAN_CHIEU] = "Dẫn chiếu"
_META_FIELDS = list(RelationshipDocumentMetadata.model_fields)


_MAX_PATHS = 20000  # chặn bùng nổ đường đi quanh các văn bản "trung tâm"


class Neo4jStore:
    """Cài `RelationshipStore`. Cạnh lưu theo (văn bản tác động) -> (văn bản bị tác động)."""

    def __init__(self, driver: AsyncDriver, *, verified_only: bool = True) -> None:
        # Cạnh mạnh chưa xác minh trong nội dung (verified=false) bị bỏ; cạnh dẫn chiếu yếu không có cờ nên giữ.
        self._verified_only = verified_only
        self._driver = driver

    async def ensure_schema(self) -> None:
        await self._driver.execute_query(
            "CREATE CONSTRAINT document_id IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE"
        )

    async def clear(self) -> None:
        await self._driver.execute_query("MATCH (n) DETACH DELETE n")

    async def upsert_documents(self, docs: list[DocumentMetadata]) -> None:
        rows = [
            {
                k: (v.isoformat() if hasattr(v, "isoformat") else v)
                for k, v in d.model_dump().items()
                if v is not None
            }
            for d in docs
        ]
        await self._driver.execute_query(
            "UNWIND $rows AS r MERGE (d:Document {id: r.id}) SET d += r", rows=rows
        )

    async def upsert_edges(self, edges: list[tuple[str, RelationshipType, str]]) -> None:
        for rel in {e[1] for e in edges}:  # tên loại cạnh lấy từ enum, không từ dữ liệu ngoài
            rows = [{"s": s, "t": t} for s, r, t in edges if r == rel]
            category = (
                RelationshipCategory.LEGAL_EFFECT
                if rel in LEGAL_EFFECT
                else RelationshipCategory.INFORMATIONAL
            )
            await self._driver.execute_query(
                "UNWIND $rows AS r MERGE (s:Document {id: r.s}) MERGE (t:Document {id: r.t}) "
                f"MERGE (s)-[e:{rel.value}]->(t) "
                "SET e.name=$name, e.category=$cat, e.changes_document=$changes",
                rows=rows,
                name=_NAMES[rel],
                cat=category.value,
                changes=rel in LEGAL_EFFECT,
            )

    async def get_relationship_trees(
        self,
        document_ids: list[str],
        relationship_types: list[RelationshipType],
        max_depth: int,
        *,
        include_outgoing: bool = False,
        full_traversal: bool = False,
    ) -> list[RelationshipTree]:
        types = relationship_types or list(RelationshipType)
        if full_traversal:
            return [
                await self._bfs_tree(i, types, int(max_depth), include_outgoing)
                for i in document_ids
            ]
        rel_pattern = "|".join(t.value for t in types)  # chỉ giá trị enum
        v = (
            " AND all(e IN relationships(p) WHERE coalesce(e.verified, true))"
            if self._verified_only
            else ""
        )
        # Đường đi không lặp node nên vòng A<->B không quay lại gốc; cạnh song song là đường riêng.
        # Bước 1 đi mọi loại cạnh đã chọn; từ bước 2 chỉ đi cạnh không yếu (xem WEAK_RELATIONSHIPS).
        deep = [t.value for t in types if t not in WEAK_RELATIONSHIPS]
        arrow_l, arrow_r = ("-", "-") if include_outgoing else ("<-", "-")
        no_repeat = "all(n IN nodes(p) WHERE size([m IN nodes(p) WHERE m = n]) = 1)"
        first = f"MATCH p = (root:Document {{id: $id}}){arrow_l}[:{rel_pattern}]{arrow_r}(x) WHERE true{v} RETURN p LIMIT $cap"
        queries = [first]
        if int(max_depth) > 1 and deep:
            pat = "|".join(deep)
            queries.append(
                f"MATCH p = (root:Document {{id: $id}}){arrow_l}[:{pat}*1..{int(max_depth)}]{arrow_r}(x) "
                f"WHERE {no_repeat}{v} RETURN p LIMIT $cap"
            )
        trees: list[RelationshipTree] = []
        for doc_id in document_ids:
            paths: list[Any] = []
            for q in queries:
                records, _, _ = await self._driver.execute_query(q, id=doc_id, cap=_MAX_PATHS)
                paths += [r["p"] for r in records]
            trees.append(self._build_tree(doc_id, paths, two_way=include_outgoing))
        return trees

    async def _bfs_tree(
        self, doc_id: str, types: list[RelationshipType], max_depth: int, two_way: bool
    ) -> RelationshipTree:
        """Duyệt theo từng tầng (BFS) mọi loại cạnh đã chọn ở mọi độ sâu, kể cả cạnh yếu và cạnh quay về node đã gặp.

        Mỗi node chỉ được mở rộng ở lần xuất hiện đầu tiên (chi phí tỷ lệ với số cạnh, không bùng nổ theo số đường đi);
        lần xuất hiện sau là lá nên cạnh vòng / cạnh thứ hai của hình thoi vẫn có mặt trong cây.
        """
        pat = "|".join(t.value for t in types)  # chỉ giá trị enum
        arrow = f"-[e:{pat}]-" if two_way else f"<-[e:{pat}]-"
        ver = " AND coalesce(e.verified, true)" if self._verified_only else ""
        query = (
            f"MATCH (u:Document){arrow}(x:Document) WHERE u.id IN $ids AND x.id <> u.id{ver} "
            "RETURN u.id AS u, x AS x, e AS e, startNode(e).id AS src ORDER BY u.id, x.id, type(e)"
        )
        records, _, _ = await self._driver.execute_query(
            "MATCH (d:Document {id: $id}) RETURN d", id=doc_id
        )
        root_meta = self._meta(records[0]["d"]) if records else None
        top: list[RelationshipNode] = []
        slots: dict[str, list[RelationshipNode]] = {
            doc_id: top
        }  # node -> danh sách con ở lần xuất hiện đầu
        frontier = [doc_id]
        for _ in range(max_depth):
            if not frontier:
                break
            records, _, _ = await self._driver.execute_query(query, ids=frontier)
            nxt: list[str] = []
            for r in records:
                x, rel = r["x"], r["e"]
                direction = "outgoing" if two_way and r["src"] == r["u"] else "incoming"
                child = self._node(rel, x, [], direction)
                slots[r["u"]].append(child)
                if x["id"] not in slots:
                    slots[x["id"]] = child.affected_by
                    nxt.append(x["id"])
            frontier = nxt
        return RelationshipTree(document_id=doc_id, metadata=root_meta, affected_by=top)

    @staticmethod
    def _meta(node: Any) -> RelationshipDocumentMetadata | None:
        props = {k: node[k] for k in _META_FIELDS if k in node}
        return RelationshipDocumentMetadata(**props) if props else None

    def _node(
        self, rel: Any, node: Any, children: list[RelationshipNode], direction: str
    ) -> RelationshipNode:
        return RelationshipNode(
            document_id=node["id"],
            metadata=self._meta(node),
            relationship=RelationshipType(rel.type),
            name=rel.get("name", rel.type),
            category=RelationshipCategory(rel.get("category", "INFORMATIONAL")),
            changes_document=bool(rel.get("changes_document", False)),
            direction=direction,
            affected_by=children,
        )

    def _build_tree(
        self, doc_id: str, paths: list[Any], *, two_way: bool = False
    ) -> RelationshipTree:
        root_meta: RelationshipDocumentMetadata | None = None
        # Khóa theo chuỗi element_id của cạnh nên cạnh song song không bị gộp.
        nodes: dict[tuple[str, ...], RelationshipNode] = {}
        top: list[RelationshipNode] = []
        for path in sorted(paths, key=lambda p: len(p.relationships)):
            root_meta = root_meta or self._meta(path.nodes[0])
            rels = list(path.relationships)
            key = tuple(r.element_id for r in rels)
            if key in nodes:
                continue
            rel, node = rels[-1], path.nodes[len(rels)]
            # đi từ gốc ra: cạnh bắt đầu ở văn bản trước nó = văn bản trước tác động lên nó (outgoing)
            prev = path.nodes[len(rels) - 1]
            outgoing = two_way and rel.start_node.element_id == prev.element_id
            direction = "outgoing" if outgoing else "incoming"
            item = self._node(rel, node, [], direction)
            nodes[key] = item
            (nodes[key[:-1]].affected_by if len(key) > 1 else top).append(item)
        return RelationshipTree(document_id=doc_id, metadata=root_meta, affected_by=top)

    async def all_document_ids(self) -> set[str]:
        records, _, _ = await self._driver.execute_query("MATCH (d:Document) RETURN d.id AS id")
        return {r["id"] for r in records}

    async def all_edges(self) -> list[tuple[str, str, str]]:
        records, _, _ = await self._driver.execute_query(
            "MATCH (s:Document)-[r]->(t:Document) RETURN s.id AS s, type(r) AS r, t.id AS t"
        )
        return [(r["s"], r["r"], r["t"]) for r in records]
