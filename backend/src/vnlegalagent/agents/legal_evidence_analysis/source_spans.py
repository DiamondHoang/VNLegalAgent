"""Resolve amendment locations and literal text from supplied evidence only.

No dataset labels or document-specific rules are used. Ambiguous locations remain
unresolved rather than borrowing a citation inside the replacement text.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from vnlegalagent.agents.temporal_validity_engine.paths import canonical_path
from vnlegalagent.contracts.agents import ScoredDocumentChunk

_ACTION = re.compile(r"(?:sửa đổi|bổ sung|thay(?: thế)?|bãi bỏ|bỏ cụm từ)", re.I)
_LABEL = re.compile(r"\b(điều|khoản)\s+(\d+[a-z]?)\b|\b(điểm)\s+([a-zđ](?:\d+)?)\b", re.I)
_QUOTED = re.compile(r'“([^”]+)”|"([^"\n]+)"', re.S)
_SUBSTITUTION = re.compile(
    r'(?:thay(?: thế)?(?: cụm từ| từ)?)\s*[“"]([^”"]+)[”"]\s+bằng(?: cụm từ| từ)?\s*[“"]([^”"]+)[”"]',
    re.I | re.S,
)
_ARTICLE = r"điều\s+\d+[a-z]?\b"
_CLAUSE_NUMBER = r"\d+[a-z]?\b"
_CLAUSE_LIST_REPEAL = re.compile(
    rf"^\s*Bãi bỏ\s+(?:các\s+)?khoản\s+({_CLAUSE_NUMBER}(?:\s*(?:,|và)\s*{_CLAUSE_NUMBER})+)\s+({_ARTICLE})",
    re.I,
)
_ARTICLE_LIST_REPEAL = re.compile(
    rf"^\s*Bãi bỏ\s+({_ARTICLE}(?:\s*(?:,|và)\s*{_ARTICLE})+)"
    r"(?=\s*(?:của\b|[.;]|$))",
    re.I,
)


_ARTICLE_HEADER = re.compile(
    r"\s*sửa đổi(?:,\s*bổ sung)?\s+(?:một số\s+(?:(?:điểm|khoản|điều)\s*,?\s*)+(?:của\s+)?)?điều\s+(\d+[a-z]?)(?:\s+như(?:\s+s\w*)?)?\s*:?\s*",
    re.I,
)


def article_header(chunk: ScoredDocumentChunk) -> str | None:
    """Tiêu đề chỉ thị chỉ nêu một Điều ("Sửa đổi, bổ sung Điều 5 như sau:"): các chỉ thị ngay sau nó thuộc Điều đó."""
    match = _ARTICLE_HEADER.fullmatch(chunk.content_text)
    return f"Điều {match[1]}" if match else None


def explicit_locator_path(
    chunk: ScoredDocumentChunk, target_number: str | None
) -> dict[str, Any] | None:
    """Chỉ thị bãi bỏ tường minh có vị trí: "Bãi bỏ [điểm X] [khoản N] Điều M Nghị định số <đích>" hoặc
    "Bãi bỏ cụm từ “...” tại [điểm X] [khoản N] Điều M"."""
    text = " ".join(chunk.content_text.split())
    named = None
    if target_number:
        named = re.match(
            rf"bãi bỏ\s+(?:điểm\s+(?P<point>[a-zđ]\d?)\s+)?(?:khoản\s+(?P<clause>\d+[a-z]?)\s+)?điều\s+(?P<article>\d+[a-z]?)\s+"
            rf"(?:của\s+)?(?:nghị định|thông tư|quyết định|nghị quyết|luật)\s+(?:số\s+)?{re.escape(target_number)}(?=\s|[,.;]|$)",
            text,
            re.I,
        )
    if named is None and target_number:
        # Mục trong danh sách bãi bỏ ở điều khoản thi hành: "Điều N của Nghị định số <đích> ..." (vd. điểm b khoản 4 Điều 28).
        titles = " ".join(_hierarchy_titles(chunk.hierarchy_path)).casefold()
        item = re.match(
            rf"điều\s+(?P<article>\d+[a-z]?)\s+của\s+(?:nghị định|thông tư|quyết định|nghị quyết|luật)\s+(?:số\s+)?"
            rf"{re.escape(target_number)}(?=\s|[,.;]|$)",
            text,
            re.I,
        )
        if item is not None and re.search(r"hiệu lực|thi hành|bãi bỏ", titles):
            return {"điều": {"nhãn": f"Điều {item['article']}"}}
    if named is not None:
        point, clause, article = named["point"], named["clause"], named["article"]
    else:
        phrase = re.match(
            r"(?:bãi bỏ|bỏ)\s+(?:cụm từ|từ)\s*[“\"][^”\"]+[”\"]\s+(?:tại|ở)\s+(?:điểm\s+(?P<point>[a-zđ]\d?)\s+)?"
            r"(?:khoản\s+(?P<clause>\d+[a-z]?)\s+)?điều\s+(?P<article>\d+[a-z]?)\b",
            text,
            re.I,
        )
        if phrase is None:
            return None
        point, clause, article = phrase["point"], phrase["clause"], phrase["article"]
    node: dict[str, Any] = {"nhãn": f"Điều {article}"}
    cursor = node
    for key, label in (
        ("khoản", clause and f"Khoản {clause}"),
        ("điểm", point and f"Điểm {point}"),
    ):
        if label:
            cursor[key] = {"nhãn": label}
            cursor = cursor[key]
    return {"điều": node}


def repealed_article_paths(chunk: ScoredDocumentChunk) -> list[dict[str, Any]]:
    """Expand explicit lists of whole articles covered by a repeal directive."""
    match = _ARTICLE_LIST_REPEAL.match(chunk.content_text)
    if match is None:
        return []
    return [
        {"điều": {"nhãn": "Điều " + article.split()[-1]}}
        for article in re.findall(_ARTICLE, match.group(1), re.I)
    ]


_LAW_KIND = (
    r"(?:quyết định|nghị quyết|nghị định|thông tư(?:\s+liên tịch)?|luật|pháp lệnh|quy chế|quy định)"
)


def repealed_single_article_path(
    chunk: ScoredDocumentChunk, target_number: str | None
) -> list[dict[str, Any]]:
    """Chỉ thị "Bãi bỏ Điều N" của đúng một điều nguyên vẹn: vị trí là Điều N, không có cấp con.
    Chỉ nhận khi đoạn chỉ gồm câu đó, hoặc câu đó nêu đúng số hiệu văn bản bị bãi bỏ và là chỉ thị duy nhất."""
    text = chunk.content_text.strip()
    if re.fullmatch(rf"bãi bỏ\s+({_ARTICLE})\s*[.;]?", text, re.I):
        article = re.search(_ARTICLE, text, re.I)
        assert article is not None
        return [{"điều": {"nhãn": "Điều " + article[0].split()[-1]}}]
    if not target_number:
        return []
    found = re.findall(
        rf"(?:^|\n|\.\s)\s*(?:điều\s+\d+[a-z]?\.\s*)?(?:\S+\s+này\s+)?bãi bỏ\s+({_ARTICLE})\s+"
        rf"(?:của\s+)?{_LAW_KIND}\s+(?:số\s+)?{re.escape(target_number)}(?=\s|[,.;]|$)",
        chunk.content_text,
        re.I,
    )
    if len(found) != 1 or len(re.findall(r"bãi bỏ", chunk.content_text, re.I)) != 1:
        return []
    return [{"điều": {"nhãn": "Điều " + found[0].split()[-1]}}]


def repealed_clause_paths(chunk: ScoredDocumentChunk) -> list[dict[str, Any]]:
    match = _CLAUSE_LIST_REPEAL.match(chunk.content_text)
    if match is None:
        return []
    article = match[2].split()[-1]
    return [
        {"điều": {"nhãn": f"Điều {article}", "khoản": {"nhãn": f"Khoản {number}"}}}
        for number in re.findall(_CLAUSE_NUMBER, match[1], re.I)
    ]


def repealed_chapter_paths(chunk: ScoredDocumentChunk, target_number: str) -> list[dict[str, Any]]:
    chapter = r"[IVXLCDM]+\b"
    matches = re.findall(
        rf"\bbãi bỏ\s+chương\s+({chapter}(?:\s*(?:,|và)\s*(?:chương\s+)?{chapter})*)"
        rf"\s+nghị định\s+(?:số\s+)?{re.escape(target_number)}(?=\s|[,.;]|$)",
        chunk.content_text,
        re.I,
    )
    return [
        {"chương": {"nhãn": f"Chương {number}"}}
        for number in dict.fromkeys(
            number.upper()
            for match in matches
            for number in re.findall(rf"\b{chapter}", match, re.I)
        )
    ]


def _labels(text: str) -> dict[str, str] | None:
    found: dict[str, str] = {}
    for match in _LABEL.finditer(text):
        level = (match.group(1) or match.group(3)).lower()
        number = match.group(2) or match.group(4)
        label = f"{level.capitalize()} {number}"
        if level in found and found[level] != label:
            return None  # multiple provisions need separate changes, not one guessed path
        found[level] = label
    return found


def _hierarchy_titles(path: dict[str, Any] | None) -> list[str]:
    titles: list[str] = []
    node: Any = path
    while isinstance(node, dict):
        if isinstance(node.get("tiêu_đề"), str):
            titles.append(node["tiêu_đề"])
        node = next((v for v in node.values() if isinstance(v, dict)), None)
    return titles


def amendment_summary_path(chunk: ScoredDocumentChunk) -> dict[str, Any] | None:
    match = re.fullmatch(
        r"\s*sửa đổi(?:,\s*bổ sung)?\s+một số (?:điểm,\s*)?khoản của điều\s+(\d+[a-z]?)"
        r"(?:\s+như sau)?\s*:?\s*",
        chunk.content_text,
        re.I,
    )
    return {"điều": {"nhãn": f"Điều {match[1]}"}} if match else None


def unnumbered_clause_addition(chunk: ScoredDocumentChunk) -> tuple[dict[str, Any], str] | None:
    match = re.fullmatch(
        r"\s*bổ sung\s+(?:01|1|một)\s+khoản\s+tại\s+điều\s+(\d+[a-z]?)\s+như sau:\s*([^\n]+?)\s*",
        chunk.content_text,
        re.I,
    )
    return ({"điều": {"nhãn": f"Điều {match[1]}"}}, match[2]) if match else None


def names_target_in_heading(chunk: ScoredDocumentChunk, target_number: str) -> bool:
    number = rf"(?<![\w/]){re.escape(target_number)}(?![\w/-])"
    return any(re.search(number, title, re.I) for title in _hierarchy_titles(chunk.hierarchy_path))


def repeal_list_article_path(
    chunk: ScoredDocumentChunk, target_number: str
) -> dict[str, Any] | None:
    heading = re.search(
        r"bãi bỏ một số điều, khoản của các nghị định sau đây:[ \t]*\r?\n", chunk.content_text, re.I
    )
    if heading is None:
        return None
    entries = re.match(
        r"(?:[ \t]*[a-zđ]\)[^\n]+(?:\n|$))+", chunk.content_text[heading.end() :], re.I
    )
    if entries is None:
        return None
    articles = re.findall(
        rf"^[ \t]*[a-zđ]\)[ \t]*điều[ \t]+(\d+[a-z]?)[ \t]+nghị định[ \t]+"
        rf"(?:số[ \t]+)?{re.escape(target_number)}(?=\s|[,.;]|$)",
        entries[0],
        re.I | re.M,
    )
    return {"điều": {"nhãn": f"Điều {articles[0]}"}} if len(articles) == 1 else None


def directive_path(
    chunk: ScoredDocumentChunk,
    target_number: str | None = None,
    *,
    repeal: bool = False,
    default_article: str | None = None,
) -> dict[str, Any] | None:
    """Location before replacement text, supplemented by amendment heading titles."""
    if repeal and target_number:
        # An implementation clause can follow unrelated provisions in a merged chunk.
        named_repeals = re.findall(
            rf"^[ \t]*(?:\d+\.[ \t]+)?bãi bỏ điều[ \t]+(\d+[a-z]?)[ \t]+"
            rf"thông tư[ \t]+(?:số[ \t]+)?{re.escape(target_number)}(?=\s|[,.;]|$)",
            chunk.content_text,
            re.I | re.M,
        )
        named_repeals.extend(
            re.findall(
                rf"(?:^|[.!?]\s+)\s*điều[ \t]+(\d+[a-z]?)[ \t]+(?:nghị định|quyết định)[ \t]+"
                rf"(?:số[ \t]+)?{re.escape(target_number)}(?=\s|[,.;]|$)"
                r"[^.!?;\n]*\bhết hiệu lực\b",
                chunk.content_text,
                re.I | re.M,
            )
        )
        named_repeals = list(dict.fromkeys(named_repeals))
        if len(named_repeals) == 1:
            return {"điều": {"nhãn": f"Điều {named_repeals[0]}"}}
    if _CLAUSE_LIST_REPEAL.match(chunk.content_text):
        return None
    combined: dict[str, str] = {}
    title_ambiguous = False
    for title in _hierarchy_titles(chunk.hierarchy_path):
        if _ACTION.search(title):
            head = title.split(":", 1)[0]
            if re.match(r"\s*bổ sung\s+(?:khoản|điểm)\s", head, re.I):
                # "Bổ sung khoản 1a trước khoản 1 Điều 33 TT … (sửa đổi Điều 2 TT …)": đơn vị mới là khoản 1a; mốc "trước/sau
                # khoản 1" và phần ngoặc chú thích không phải vị trí.
                head = re.sub(r"\([^)]*\)", " ", head)
                head = re.sub(
                    r"\s+(?:vào\s+)?(?:sau|trước)\s+(?:khoản|điểm)\s+[\w.]+", "", head, flags=re.I
                )
            labels = _labels(head)
            if labels is None:
                title_ambiguous = True  # "khoản 8 và khoản 9 Điều 9": chỉ dùng được nếu chính đoạn nêu rõ một vị trí
                continue
            combined.update(labels)
    # Never parse legal citations inside a quoted replacement paragraph.
    leading = re.split(r'[“"\n:]|\bbằng\b', chunk.content_text, maxsplit=1, flags=re.I)[0]
    if _ACTION.match(leading.strip()):
        # A directive can name the original article and the location in an earlier
        # amending decision. Use the latter when that decision is the pair's target.
        previous = (
            re.search(
                rf"\bđược sửa đổi, bổ sung tại\s+(.+?)\s+quyết định\s+số\s+{re.escape(target_number)}(?=\s|[,.;]|$)",
                leading,
                re.I,
            )
            if target_number
            else None
        )
        if previous is None and re.match(r"\s*bổ sung\s+(?:khoản|điểm)\s", leading, re.I):
            # "Bổ sung khoản 1b sau khoản 1 Điều 4": đơn vị mới là khoản 1b; "sau khoản 1" chỉ là mốc vị trí.
            leading = re.sub(
                r"\s+(?:vào\s+)?sau\s+(?:khoản|điểm)\s+[\w.]+", "", leading, flags=re.I
            )
        if previous is None:
            # "Sửa đổi c khoản 1 Điều 8": chữ cái đứng ngay trước "khoản" là điểm (văn bản viết thiếu chữ "điểm").
            leading = re.sub(
                r"^(\s*(?:sửa đổi(?:,\s*bổ sung)?|bổ sung|bãi bỏ)\s+)([a-zđ])\s+(?=khoản\s+\d)",
                lambda m: f"{m[1]}điểm {m[2]} ",
                leading,
                flags=re.I,
            )
        labels = _labels(previous[1] if previous else leading)
        if labels is None:
            return None
        combined.update(labels)
        if title_ambiguous and "khoản" in labels:
            title_ambiguous = False  # đoạn tự nêu đúng một khoản: lấy theo đoạn
    if title_ambiguous:
        return None
    if not combined:
        # "Quy định tại điểm a khoản 2 Điều 5a Quy định ban hành kèm theo Quyết định số … được bổ sung tại Điều 1 …":
        # vị trí là phần sau "tại" cho tới "Quy định ban hành kèm theo".
        located = re.match(
            r"\s*quy định tại\s+((?:điểm|khoản)\s+[\w.]+(?:\s+(?:khoản|điều)\s+\w+)*)\s+quy định ban hành kèm theo\b"
            r"[^.]*?\bđược\s+(?:sửa đổi|bổ sung)\b",
            chunk.content_text,
            re.I,
        )
        if located and (labels := _labels(located[1])):
            combined.update(labels)
    substitutions = list(_SUBSTITUTION.finditer(chunk.content_text))
    if len(substitutions) == 1 and not chunk.content_text[: substitutions[0].start()].strip():
        suffix = chunk.content_text[substitutions[0].end() :]
        locator = re.match(r'\s+(?:tại|ở)\s+([^\n:;“”"]+)', suffix, re.I)
        if locator:
            labels = _labels(locator.group(1))
            if labels is None:
                return None
            combined.update(labels)
    if "điều" not in combined and default_article and combined:
        combined["điều"] = (
            default_article  # chỉ thị không ghi Điều: lấy Điều từ tiêu đề chỉ thị đứng ngay trước
        )
    if "điều" not in combined:
        return None
    if "khoản" in combined and "điểm" in combined:
        # "điểm c mục 3.1 khoản 3": mục đánh số thập phân nằm giữa khoản và điểm.
        sub = re.search(r"\bmục\s+(\d+\.\d+[a-z]?)\b", leading, re.I)
        if sub:
            combined["mục"] = f"Mục {sub[1]}"
        # "tiết a1 điểm a mục 2.1 khoản 2": tiết nằm dưới điểm.
        tiet = re.search(r"\btiết\s+([a-zđ]\d+)\b", leading, re.I)
        if tiet:
            combined["tiết"] = f"Tiết {tiet[1]}"
    path: dict[str, Any] = {}
    cursor = path
    for level in ("điều", "khoản", "mục", "điểm", "tiết"):
        if level in combined:
            cursor[level] = {"nhãn": combined[level]}
            cursor = cursor[level]
    return path


def path_matches(chunk: ScoredDocumentChunk, path: dict[str, Any] | None) -> bool:
    wanted = tuple(x.casefold() for x in canonical_path(path))
    actual = tuple(x.casefold() for x in canonical_path(chunk.hierarchy_path))
    # Source metadata can contain chapter ancestors absent from the amendment locator.
    return bool(wanted) and len(actual) >= len(wanted) and actual[-len(wanted) :] == wanted


def replacement_text(chunk: ScoredDocumentChunk) -> str | None:
    """Return the original quoted payload after an explicit amendment directive."""
    content = chunk.content_text
    prefix = re.split(r'[“"]', content, maxsplit=1)[0]
    headings = " ".join(_hierarchy_titles(chunk.hierarchy_path))
    if not (
        (_ACTION.search(prefix) and re.search(r"như sau|bằng", prefix, re.I))
        or (not prefix.strip() and _ACTION.search(headings) and "như sau" in headings.casefold())
    ):
        return None
    matches = list(_QUOTED.finditer(content))
    # More than one quote can describe separate substitutions: keep LLM's segmentation.
    if len(matches) != 1:
        return None
    return next(group for group in matches[0].groups() if group is not None)


def unclosed_replacement_text(chunk: ScoredDocumentChunk) -> str | None:
    """Nội dung thay thế khi chỉ thị mở trích dẫn nhưng dấu đóng nằm ở đoạn sau: lấy phần sau dấu mở đến hết đoạn."""
    content = chunk.content_text
    prefix = re.split(r'[“"]', content, maxsplit=1)[0]
    if not (_ACTION.search(prefix) and re.search(r"như sau|bằng", prefix, re.I)):
        return None
    if _QUOTED.search(content):
        return None  # dấu đóng có trong đoạn: replacement_text xử lý
    opens = [i for i in (content.find("“"), content.find('"')) if i >= 0]
    if not opens:
        # Nguồn mất dấu mở: "Sửa đổi, bổ sung Điều 41 như sau:\n<nội dung>" — nội dung sau dòng chỉ thị là văn bản thay thế.
        directive = re.search(r"như sau\s*:\s*", content, re.I)
        rest = content[directive.end() :] if directive else ""
        return rest.strip() or None
    tail = content[min(opens) + 1 :].strip()
    return tail or None


def substitution_text(chunk: ScoredDocumentChunk) -> tuple[str, str] | None:
    matches = list(_SUBSTITUTION.finditer(chunk.content_text))
    if len(matches) != 1:
        return None
    return matches[0].group(1), matches[0].group(2)


def continued_replacement(
    chunk: ScoredDocumentChunk, chunks: Iterable[ScoredDocumentChunk], opening_text: str | None
) -> tuple[str, str] | None:
    """Join a quoted amendment opener to its immediate closing chunk."""
    opening = chunk.content_text.strip()
    if not re.fullmatch(r"“\d+[a-z]?\.\s+[^“”\n]+như sau:", opening, re.I):
        return None
    if opening_text is not None and " ".join(opening[1:].split()) != " ".join(
        opening_text.strip('“”" ').split()
    ):
        return None
    chunk_key = re.fullmatch(r"(.+)_(\d{6})_[^_]+", chunk.chunk_id)
    if chunk_key is None:
        return None
    next_prefix = f"{chunk_key[1]}_{int(chunk_key[2]) + 1:06d}_"
    following = [
        candidate
        for candidate in chunks
        if candidate.doc_id == chunk.doc_id and candidate.chunk_id.startswith(next_prefix)
    ]
    if len(following) != 1:
        return None
    tail = re.fullmatch(r"([^“”]+)”\.?", following[0].content_text.strip())
    if tail is None:
        return None
    return opening[1:] + "\n" + tail[1].rstrip(), following[0].chunk_id


_LISTED_ITEM = re.compile(
    rf"(?:(?:khoản\s+(?P<clause>{_CLAUSE_NUMBER})\s+)?(?P<article>{_ARTICLE}))"
    rf"|(?P<more>\d+[a-z]?\b)",
    re.I,
)


def repealed_listed_paths(
    chunk: ScoredDocumentChunk, target_number: str | None
) -> list[dict[str, Any]]:
    """Dòng liệt kê "a) Điều 30, khoản 2 Điều 33 Nghị định số <đích> ..." trong chỉ thị bãi bỏ nhiều văn bản.
    Chỉ nhận khi phần liệt kê trước tên văn bản đích gồm toàn "Điều N", "khoản K Điều N" và số điều viết tắt."""
    if not target_number:
        return []
    line_re = re.compile(
        rf"(?:^|\n)\s*[a-zđ]\)\s*(?P<head>[^\n]*?)\s+(?:của\s+)?{_LAW_KIND}\s+(?:số\s+)?{re.escape(target_number)}"
        r"(?=\s|[,.;]|$)",
        re.I,
    )
    matches = list(line_re.finditer(chunk.content_text))
    if len(matches) != 1:
        return []
    head = matches[0]["head"].strip()
    paths: list[dict[str, Any]] = []
    pos, last_article = 0, False
    for item in _LISTED_ITEM.finditer(head):
        if head[pos : item.start()].strip(" ,;") not in ("", "và"):
            return []
        pos = item.end()
        if item["article"]:
            number = item["article"].split()[-1]
            node: dict[str, Any] = {"nhãn": f"Điều {number}"}
            if item["clause"]:
                node["khoản"] = {"nhãn": f"Khoản {item['clause']}"}
            last_article = not item["clause"]
        elif last_article:
            node = {"nhãn": f"Điều {item['more']}"}
        else:
            return []
        paths.append({"điều": node})
    return paths if paths and not head[pos:].strip(" ,;") else []
