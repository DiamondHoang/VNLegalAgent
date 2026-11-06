# Cấu hình truy hồi đã chốt — làn semantic

Chốt ngày 2026-10-31, đo trên 1.000 câu (`experiments/fullscale/BEST.md`),
corpus 617.649 điều khoản thuộc 10.718 văn bản.

## Cấu hình

| khâu | giá trị | nằm ở đâu trong mã |
|---|---|---|
| kênh 1 — vector | BGE-M3 dense, named vector `dense`, prefetch 200 | `infrastructure/qdrant/semantic_store.py` |
| kênh 2 — từ vựng | BM25 trên **tên văn bản + nội dung**, k1 = 0,9, b = 1,0, prefetch 200 | `infrastructure/lexical/bm25_store.py` |
| hợp nhất | RRF có trọng số **1:1**, k = 20 → 200 ứng viên | `retrieval/semantic/fusion.py` |
| chấm lại | bge-reranker-v2-m3, **200 cặp**, nội dung cắt 4.000 ký tự | `retrieval/semantic/rerank.py` |
| text cho reranker | `<tên văn bản> › <nguyên văn>` — **không** tiền tố phân cấp | `retrieval/semantic/rerank.py` |
| ngữ cảnh điều cha | 1 khoản đầu, trần 250 ký tự, **chỉ** chunk < 200 ký tự | `retrieval/semantic/parent_context.py` |
| số trả về | 20 điều khoản phẳng, không gộp theo Điều | `FINAL_TOP_K` trong `retrieval/semantic/service.py` |

## Kết quả

| | R@1 | R@10 | trần (rec@200) |
|---|---|---|---|
| một kênh, chấm lại 50 | 0,303 | 0,561 | 0,775 |
| **cấu hình này** | **0,491** | **0,790** | **0,904** |
| tầng A — điều khoản ngắn (646 câu) | 0,358 | 0,706 | 0,861 |
| tầng B — tự đủ nghĩa (354 câu) | 0,735 | 0,944 | 0,983 |

Độ trễ: vector 38 ms + BM25/RRF 21 ms + cross-encoder 2.918 ms ≈ **3,0
giây/câu**. Cross-encoder chiếm 98%. Hạ độ sâu chấm lại xuống 50 thì còn
≈0,8 giây và R@10 = 0,718.

## Nghiệm thu — mã chính có tái lập được số đo không

Mọi con số ở trên đo bằng các script trong `experiments/fullscale/`, vốn
không chạm vào `src/`. `experiments/fullscale/verify_src.py` chạy lại đúng
1.000 câu đó **qua đường mã chính** (Qdrant + BM25 → RRF → PostgreSQL →
cross-encoder) và so lại:

| | R@1 | R@5 | R@10 | MRR@10 | rec@200 |
|---|---|---|---|---|---|
| thí nghiệm | 0,491 | 0,720 | 0,790 | 0,588 | 0,904 |
| **mã chính** | **0,486** | **0,714** | **0,784** | **0,583** | **0,897** |
| tầng A — mã chính | 0,353 | 0,612 | 0,700 | 0,462 | 0,853 |
| tầng B — mã chính | 0,729 | 0,901 | 0,938 | 0,805 | 0,977 |

Lệch lớn nhất 0,008 điểm; độ trễ trung vị 2.830 ms/câu.

**Cả 15 ô đều thấp hơn mốc, không ô nào cao hơn.** Lệch một chiều đều đặn
không phải nhiễu — nó là một khác biệt có hệ thống: chỉ mục BM25 của mã
chính dựng từ `documents.title` trong PostgreSQL, còn thí nghiệm dựng từ
`data/export/metadata.json`, và độ dài trung bình đã lệch sẵn (109,4 so với
109,9 âm tiết). Vài văn bản có tiêu đề rỗng ở kho mà không rỗng ở file.
Muốn đóng nốt khoảng đó thì sửa **dữ liệu**, không phải code.

Chạy lại: `python experiments/fullscale/verify_src.py` (≈50 phút, chạy
nhiều lần được, tiến độ ghi ở `out/verify_src.json`). Cột `pre`/`post` trong
file đó là hạng trước và sau khi chấm lại — nếu một ngày số đo trôi, hai cột
ấy nói ngay lệch ở khâu truy hồi hay khâu chấm lại.

## Dựng chỉ mục BM25

Chỉ mục không nằm trong repo (ba tệp, khoảng 63 MB). Dựng lại từ PostgreSQL:

```bash
python database/bm25/build_index.py
```

Mặc định ghi ra `data/bm25`, và đó cũng là chỗ hệ tự tìm — dựng xong là chạy,
không phải khai báo gì. Để chỉ mục ở chỗ khác thì trỏ `VNLEGAL_BM25_DIR` vào
đó.

Không có chỉ mục thì hệ chạy **một kênh** — kém hơn, không hỏng. Dấu hiệu
nhận biết: dòng tiến trình của CLI ở bước `qdrant` không ghi `(vector + BM25)`.

## Đã thử và LOẠI — đừng làm lại

| | số đo |
|---|---|
| sparse học được của BGE-M3 làm kênh 2 | 0,766 — tệ hơn dense thuần 0,775 |
| BM25 chỉ nội dung, không có tên văn bản | 0,782 — đúng bằng dense thuần |
| lặp tên văn bản ×2, ×3 trong chỉ mục | 0,898 / 0,897 — b = 1,0 phạt chính độ dài vừa sinh ra |
| prefetch từ vựng 400, 800 | 0,885 / 0,882 — không hơn 200 |
| trọng số RRF 3:1, 5:1 | 0,843 / 0,775 — kém hẳn 1:1 |
| BM25 b = 0,3 / 0,5 / 0,75 | tầng A 0,749 / 0,794 / 0,830 — đơn điệu, 1,0 thắng |
| tiền tố phân cấp trong text chấm lại | hoà trong ±3 điểm, đắt thêm 43% ký tự |
| tách từ bằng underthesea | 0,881 — thua có ý nghĩa (p = 0,001, qua Holm) |
| tách âm tiết + bigram | 0,893 — không có bằng chứng hơn, chỉ mục phình 3,7 lần |
| ngữ cảnh điều cha liều cao | tầng A +5,9 nhưng tầng B −5,9 — chuyển dịch, không phải cải thiện |
| gộp đầu ra theo Điều | 0,798 so với gói phẳng 0,841 |

## Hai dè dặt

1. **`b = 1,0` nằm ở biên** khoảng cho phép. Hiệu ứng lớn và đơn điệu nên khả
   năng là thật, nhưng chọn giá trị biên luôn có mùi khớp quá mức với bộ đề.
2. **Bộ đề chỉ có 4 câu trích số hiệu văn bản.** Trọng số 1:1 vì vậy được khớp
   với một phân bố thiếu hẳn loại truy vấn mà BM25 mạnh nhất.
