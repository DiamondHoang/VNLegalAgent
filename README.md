# VNLegalAgent

## Dữ liệu

Truy cập và tải dữ liệu của dự án từ [thư mục Google Drive](https://drive.google.com/drive/folders/1I3vzTAizTtOmZQSP6VEQRjMskaqeg14R?usp=sharing).

## Quy tắc Git bắt buộc

**Không commit trực tiếp vào branch `main`.** Mọi thay đổi phải được thực hiện
trên một branch riêng, sau đó tạo Pull Request để review và merge vào `main`.

## Quy trình commit

1. Đồng bộ branch `main`:

   ```powershell
   git switch main
   git pull origin main
   ```

2. Tạo branch cho công việc. Dùng tên ngắn, mô tả rõ mục đích:

   ```powershell
   git switch -c feature/ten-chuc-nang
   ```

   Ví dụ:

   ```powershell
   git switch -c feature/document-chunker
   git switch -c fix/chunk-hierarchy
   ```

3. Kiểm tra các file thay đổi trước khi commit:

   ```powershell
   git status
   git diff
   ```

4. Chỉ thêm các file thuộc công việc hiện tại, rồi commit:

   ```powershell
   git add processing/chunk_documents.py
   git commit -m "feat: them document chunker"
   ```

5. Push branch lên remote:

   ```powershell
   git push -u origin feature/ten-chuc-nang
   ```

6. Tạo Pull Request từ branch của bạn vào `main`. Chỉ merge sau khi đã review.

## Trước khi tạo Pull Request

```powershell
git status
git diff main...HEAD
```

- Không đưa `.venv`, file checkpoint, embedding output hoặc dữ liệu sinh ra vào commit.
- Không dùng `git add .` nếu chưa kiểm tra `git status`.
- Không dùng `git push origin main`.
