"""Ghi đáp án hoàn chỉnh (data/answers/*.json, viết thủ công) vào e2e_240.jsonl; giữ nguyên văn điều khoản ở trường context.
Chạy sau build_v4.py: python -X utf8 dataset/build/e2e_240/apply_answers.py
Chạy lại build_v4.py sẽ đưa groundtruth về dạng nguyên văn; cần chạy script này để áp lại đáp án.
"""
import json, glob, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
P = ROOT / "dataset/e2e/e2e_240.jsonl"
ans = {}
for f in sorted(glob.glob(str(ROOT / "dataset/build/e2e_240/data/answers/*.json"))):
    d = json.loads(Path(f).read_text(encoding="utf-8"))
    dup = set(d) & set(ans)
    assert not dup, dup
    ans.update(d)
rows = [json.loads(s) for s in P.read_text(encoding="utf-8").splitlines() if s.strip()]
ids = {r["sample_id"] for r in rows}
assert set(ans) == ids, (len(ans), sorted(ids - set(ans))[:5], sorted(set(ans) - ids)[:5])
# bổ sung chunk liền kề cho các câu context bị cắt (v4_fix7.json: {số thứ tự: [[chunk_id, text], ...]})
fix = json.loads((ROOT / "dataset/build/e2e_240/data/v4_fix7.json").read_text(encoding="utf-8"))
for r in rows:
    extra = fix.get("%d" % int(r["sample_id"].rsplit("-", 1)[1]))
    if extra:
        for cid, t in extra:
            if cid not in r["reference_context_ids"]:
                r["reference_context_ids"].append(cid)
                r["context"].append(t)
                r["required_evidence_groups"].append([cid])
for r in rows:
    r["groundtruth"] = ans[r["sample_id"]]
    r["annotation_metadata"]["method"] = "source_grounded_v4_written_answer"
P.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
print("applied", len(rows))
