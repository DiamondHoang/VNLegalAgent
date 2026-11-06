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

## Dựng chỉ mục BM25

Chỉ mục không nằm trong repo (ba tệp, khoảng 63 MB). Dựng lại từ PostgreSQL:

```bash
python database/bm25/build_index.py --out data/bm25
export VNLEGAL_BM25_DIR=$PWD/data/bm25
```

Thiếu `VNLEGAL_BM25_DIR` thì hệ chạy **một kênh** — kém hơn, không hỏng, và
dòng tiến trình của CLI sẽ không ghi `(vector + BM25)`.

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
