# Quy ước của repo

## Cấu trúc

- Mỗi khóa là một thư mục ở gốc. Thư mục gốc không bắt đầu bằng `_` hoặc `.` là một khóa.
- Tên khóa: chữ thường, không dấu, nối bằng gạch ngang, ví dụ `ai-engineer`.
- Chương: `NN-ten.md`. Code của chương: `code/chNN/`.
- Lời giải: `loi-giai/chNN.md`, code lời giải: `loi-giai/code/chNN/`.

## Khóa tự chứa

- Mỗi khóa có `requirements.txt`, `.venv`, test và `runs/` riêng.
- Không import code giữa các khóa. Code trong `code/chNN/` cũng không import từ chương khác.
- Mọi lệnh của khóa, kể cả `pytest`, chạy **trong thư mục khóa**, không chạy từ gốc repo.
- Tên module và file test không trùng nhau trong một khóa, và không trùng tên thư viện.

## Bài làm của người học

Đặt trong `<khoa>/bai-lam/chNN/`, commit riêng với phần giáo trình. Chỉ tạo thư mục khi cần.

Repo công khai, nên chạy `python _cong-cu/kiem_tra.py` trước khi commit bài làm, và để API key trong biến môi trường, không viết trong code. Với bài làm, công cụ chỉ tìm khóa bí mật, email và đường dẫn máy, không kiểm định dạng hay link.

## Git

- Nhánh `main` luôn đọc được.
- Việc lớn làm trên nhánh `<khoa>/<viec>` hoặc `repo/<viec>`, gộp bằng squash.
- Sửa lỗi chính tả thì commit thẳng vào `main`.
- Commit: `<khoa>: <việc>` hoặc `repo: <việc>`. Phần thân nói **vì sao** sửa.
- Repo công khai, nên dùng email noreply của GitHub khi commit (Settings → Emails).

### Tag

Gắn `<khoa>-v1.0` khi khóa đủ nội dung. Sau đó:

- thêm nội dung: tăng số sau (`v1.0` → `v1.1`);
- đổi cấu trúc làm hỏng link cũ: tăng số trước (`v1.x` → `v2.0`).

## Giấy phép

Bài viết theo CC BY 4.0, code theo MIT (xem [README.md](README.md#giấy-phép)). Đóng góp vào repo nghĩa là bạn đồng ý phát hành theo hai giấy phép này. Chỉ đưa vào nội dung bạn tự viết hoặc có quyền phát hành lại; nội dung có giấy phép khác thì đặt file giấy phép riêng trong thư mục khóa.

## Không commit

- Dữ liệu, model, bí mật (API key, token, file `.env`), thông tin nội bộ của nơi làm việc.
- `.gitignore` chặn `data/`, `runs/`, `*.pt`, `*.db`, `*.joblib` ở mọi cấp.
  Git bỏ qua **âm thầm**: file đặt trong `data/` sẽ không lên repo mà không có cảnh báo.
  Dữ liệu mẫu cần commit thì đặt trong thư mục tên khác, ví dụ `corpus/`.

## Cách viết

- Tiếng Việt, câu ngắn, giữ thuật ngữ tiếng Anh thông dụng, xưng "bạn", diễn đạt bằng lời của mình.
- UTF-8 không BOM, xuống dòng LF, tên file ASCII không dấu cách.
- Công thức hiển thị dùng khối ` ```math `. Không đặt ký tự `|` của công thức trong bảng. Sơ đồ dùng Mermaid.
- Chương theo khuôn trong [_mau-khoa-hoc/01-chuong-mau.md](_mau-khoa-hoc/01-chuong-mau.md).
- Đầu ra trong tài liệu chép nguyên văn từ lần chạy thật. Kết quả trái kỳ vọng thì ghi đúng và giải thích.
- Cái gì chưa chạy phải ghi "chưa chạy". Số từ API, judge hoặc token giả phải ghi "mô phỏng".
- Code gọn, chạy được trên CPU trong khoảng 1 phút, seed tường minh. Docstring đầu file ghi lệnh chạy.
- Link ngoài: chỉ dẫn link bạn đã mở kiểm tra; ghi rõ nếu trả phí hoặc phụ thuộc phiên bản.
- Không ghi tên công ty, khách hàng, công cụ nội bộ, email, đường dẫn máy cá nhân. Email ví dụ dùng `example.com`.

## Trước khi commit

Chạy từ gốc repo, rồi chạy `pytest -q` trong thư mục khóa bạn sửa:

```bash
python _cong-cu/kiem_tra.py
```

Công cụ kiểm những file sẽ lên GitHub: file đã track và file mới chưa bị ignore. Sửa công cụ thì chạy thêm:

```bash
python -m unittest discover -s _cong-cu
```

## Thêm khóa mới

- [ ] Chép `_mau-khoa-hoc/` thành thư mục khóa ở gốc và đổi tên.
- [ ] Điền mọi chỗ `<...>`.
- [ ] Tạo `requirements.txt` cho khóa, và `pytest.ini` nếu có code.
- [ ] Thêm một dòng vào bảng khóa trong [README.md](README.md).
- [ ] Chạy `python _cong-cu/kiem_tra.py`.
