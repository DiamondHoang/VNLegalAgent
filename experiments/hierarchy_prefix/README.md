# Thí nghiệm: gắn vị trí phân cấp vào văn bản đem đi embed

## Câu hỏi

Index hiện tại (bản dữ liệu 2026-09-24) embed **mỗi `content_text`**. Nhiều
chunk lá không mang nghĩa trọn vẹn khi đứng một mình — chủ thể của quy định
nằm ở tiêu đề Điều/Chương phía trên:

```
hierarchy_path = {"điều": {"nhãn": "Điều 7",
                           "tiêu_đề": "Thẩm định điều chỉnh cục bộ quy hoạch đô thị và nông thôn",
                           "khoản": {"nhãn": "Khoản 5"}}}
content_text   = "Thời gian thẩm định không quá 30 ngày kể từ ngày nhận đủ hồ sơ hợp lệ."
```

Nội dung nói "30 ngày", nhưng **thẩm định cái gì** thì chỉ tiêu đề Điều mới
trả lời. Gắn vị trí vào trước khi embed có cải thiện khả năng truy vấn không?

## Ba biến thể, không phải hai

| | Văn bản đem đi embed |
|---|---|
| `V0` | `content_text` — tái hiện index hiện tại |
| `V1` | `Điều 7 › Khoản 5` + nội dung — **chỉ nhãn** |
| `V2` | `Điều 7. Thẩm định điều chỉnh cục bộ… › Khoản 5` + nội dung — **nhãn + tiêu đề** |

Tách V1/V2 vì "vị trí" và "tiêu đề" là hai giả thuyết khác nhau. Nếu gộp làm
một thì có cải thiện cũng không biết nên nhân rộng cái gì.

## Hai tầng câu hỏi, không phải một

* **Nhóm A — phụ thuộc phân cấp.** Chunk ngắn, tiêu đề cha mang thông tin mà
  nội dung không có. Đây là nhóm giả thuyết dự đoán sẽ tốt lên.
* **Nhóm B — đối chứng, tự đủ nghĩa.** Chunk dài, đọc một mình vẫn hiểu. Nếu
  V2 tụt dưới V0 ở nhóm này thì tiền tố đang **làm loãng** chunk vốn đang chạy
  tốt, và nhân rộng toàn corpus là đánh đổi chứ không phải cải thiện.

Không có nhóm B thì thí nghiệm chỉ chứng minh được điều mình muốn tin.

**Quy tắc bắt buộc:** câu hỏi không được nhắc nhãn Điều/Chương/Khoản/Điểm.
Nếu nhắc thì V1/V2 đã có sẵn đáp án trong văn bản đã index và thắng mà không
cần truy vấn gì. `build_gold_set.py` **từ chối xuất file** nếu phát hiện rò,
chứ không âm thầm bỏ câu đó.

## Quy mô đã chốt

| | |
|---|---|
| Mẫu | 69 văn bản, **5.002 chunk** (trọn văn bản, chọn ngẫu nhiên seed 20260924) |
| Có phân cấp | 4.451 (88,98%) — và **cả 4.451 đều có `tiêu_đề`** |
| Chunk ≤50 ký tự | 478 (9,56%; toàn corpus là 11,19% → mẫu không lệch) |
| Gold set | **59 câu** = 32 nhóm A + 27 nhóm B |
| Lượt embed | 5.002 × 3 + 59 = **15.065** |

Mẫu được chọn **trung lập** (chỉ lọc theo số chunk mỗi văn bản), không ưu tiên
chunk ngắn. Việc phân tầng nằm ở gold set, nơi nó được ghi nhãn và báo cáo
riêng — không nằm ở corpus đem đi tìm.

## Đã loại 14/75 ứng viên

Đọc rồi mới thấy nhiều chunk "phụ thuộc phân cấp" **không trả lời được câu hỏi
nào cả**: `"Nhiệm vụ"` (8 ký tự), `"Về thủy lợi"` (11), `"Khám chữa bệnh:"`,
`"Người có đất thu hồi bao gồm:"` — đó là tiêu đề mục hoặc câu dẫn, danh sách
thật nằm ở chunk anh em. Gắn tiền tố vào cũng không ai hỏi chúng.

Tỷ lệ 18,7% này tự nó là một kết quả: **một phần đáng kể chunk phụ thuộc phân
cấp hỏng ở mức chia chunk, không phải ở mức embedding.** Tiền tố không chữa
được nhóm đó.

## Chạy

Bước 1–2 và 4 chạy được ở bất cứ đâu (chỉ stdlib). Bước 3 cần GPU + venv có
`FlagEmbedding`, nên **phải chạy trên máy bạn**.

```bash
# 1. lấy mẫu (~11 giây)
python experiments/hierarchy_prefix/sample_chunks.py

# 2. chọn ứng viên + dựng gold set (đã có sẵn kết quả trong out/)
python experiments/hierarchy_prefix/build_gold_candidates.py
python experiments/hierarchy_prefix/build_gold_set.py

# 3. embed ba biến thể  <-- BƯỚC NẶNG, chạy trên máy có GPU
python experiments/hierarchy_prefix/embed_variants.py --device auto

# 4. chấm điểm
python experiments/hierarchy_prefix/evaluate.py
```

### Bước 3 có checkpoint — ngắt giữa chừng không mất gì

15.065 lượt embed là hàng giờ trên CPU, nên bước 3 ghi xuống đĩa theo từng
batch và chạy tiếp được. Sập nguồn, OOM, Ctrl-C — **chạy lại đúng lệnh cũ**:

```bash
python experiments/hierarchy_prefix/embed_variants.py --device auto
#   resuming: 7,204/15,065 embeddings already on disk
#     V0: 5,002
#     V1: 2,202
```

Mỗi `.npy` được cấp phát sẵn trên đĩa và điền tại chỗ; `out/emb_checkpoint.json`
ghi số dòng đã xong, viết kiểu atomic nên sập giữa lúc ghi cũng không hỏng.

Checkpoint gắn với **vân tay của lần chạy** (model, `max_length`, ngưỡng cắt ký
tự, float16, và danh tính của chính mẫu dữ liệu). Đổi bất kỳ thứ nào trong đó
rồi chạy tiếp sẽ trộn hai cấu hình vào cùng một ma trận mà không ai nhận ra —
nên script **từ chối chạy tiếp** và bảo bạn dùng `--restart`.

Kiểm thử:

```bash
python -m unittest discover -s experiments/hierarchy_prefix -t .
```

22 test, trong đó `test_resumed_run_equals_clean_run` cố tình cho embedder sập
giữa chừng rồi so ma trận ghép lại với ma trận chạy một mạch — phải giống từng
byte. Một checkpoint làm sai lệch kết quả còn tệ hơn không có checkpoint: lần
chạy vẫn hoàn tất, số liệu vẫn trông hợp lý, và không gì báo rằng ma trận được
khâu từ hai lượt không khớp nhau.

## Đọc kết quả thế nào

`evaluate.py` in recall@1/5/10, MRR@10 và hạng trung vị, **tách theo nhóm A/B**,
kèm số câu tốt lên / xấu đi / không đổi và một **sign test**.

Với 32 câu nhóm A, chênh 3 điểm phần trăm recall@10 chỉ là **một câu đổi ý**.
Đừng đọc riêng con số phần trăm. Kết luận chỉ nên rút ra khi sign test cho
p < 0,05 — và ngay cả khi đó thì đây vẫn là mẫu 5.002/672.614 chunk, nên nó
chỉ ra hướng chứ chưa phải bằng chứng cho toàn corpus.

Bốn khả năng và ý nghĩa:

| Kết quả | Kết luận |
|---|---|
| V2 > V0 ở A, V2 ≈ V0 ở B | Giả thuyết đúng, nhân rộng được |
| V2 > V0 ở A, V2 < V0 ở B | Đánh đổi — chỉ nên gắn tiền tố cho chunk ngắn |
| V1 ≈ V0, V2 > V0 | Tiêu đề mới là thứ có tác dụng, không phải nhãn |
| V1 ≈ V2 ≈ V0 | Vấn đề nằm ở chia chunk, không phải ở embedding |

## Ghi chú trung thực

* Toàn bộ `question` là **derived expected output** theo `docs/TASKS.md`; mọi
  `gold_chunk_id` là chunk thật trong bản export 2026-09-24.
* Pipeline gốc chặn text trên 30.000 ký tự. Mẫu có chunk 104.856 ký tự, nghĩa
  là **một số chunk có thể chưa từng nằm trong index Qdrant thật**. Script cắt
  nội dung *trước* khi gắn tiền tố nên ba biến thể luôn mang cùng phần nội dung.
* Vector được làm tròn qua float16 giống collection thật (`datatype=FLOAT16`).
* Thí nghiệm này **không** đụng tới Qdrant hay PostgreSQL đang chạy.
