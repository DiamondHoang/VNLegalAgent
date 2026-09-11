# VNLegalAgent

## Dữ liệu

Truy cập và tải dữ liệu của dự án từ [thư mục Google Drive](https://drive.google.com/drive/folders/1I3vzTAizTtOmZQSP6VEQRjMskaqeg14R?usp=sharing).

## Quy tắc Git bắt buộc

**Không commit trực tiếp vào branch `main`.** Mọi thay đổi phải được thực hiện
trên một branch riêng, sau đó tạo Pull Request để review và merge vào `main`.

## Quy ước commit message

Dự án sử dụng định dạng [Conventional Commits](https://www.conventionalcommits.org/):

```text
<type>(<scope>): <mô tả ngắn>
```

`scope` là tùy chọn. Một số `type` thường dùng:

- `feat`: thêm tính năng mới.
- `fix`: sửa lỗi.
- `docs`: chỉ thay đổi tài liệu.
- `refactor`: tái cấu trúc code nhưng không thay đổi hành vi.
- `test`: thêm hoặc sửa kiểm thử.
- `perf`: cải thiện hiệu năng.
- `chore`: công việc bảo trì, cấu hình hoặc dependency.

Viết mô tả ngắn gọn, dùng chữ thường và không đặt dấu chấm ở cuối. Ví dụ:

```text
feat(crawler): add document detail parser
fix(processing): preserve chunk hierarchy
docs: add commit conventions
refactor(embedding): move imports to module level
```

Với thay đổi không tương thích ngược, thêm `!` sau `type` hoặc `scope`, ví dụ:
`feat(api)!: change document response schema`.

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
