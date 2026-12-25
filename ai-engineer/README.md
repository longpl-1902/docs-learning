# Giáo trình AI Engineer: từ nền tảng đến vận hành

[← Trang chủ: các khóa học](../README.md)

Giáo trình tự học khoảng 13–14 tháng ở nhịp 12 giờ mỗi tuần, đi từ lập trình và toán đến việc xây, đo và vận hành hệ thống AI thật. Mỗi chương có lý thuyết kèm chứng minh, code chạy được, bài tập và một **cổng kiểm tra** phải qua trước khi đi tiếp.

> **Đọc không thôi thì không đủ.** Giáo trình này cho bạn con đường, kiến thức cốt lõi và thước đo. Năng lực đến từ việc tự làm bài tập, tự viết lại code và hoàn thành đồ án. Nếu chỉ có thời gian cho một nửa, hãy bỏ bớt phần đọc, đừng bỏ phần làm.

## Lộ trình

```mermaid
flowchart LR
    A[00 Kiểm tra<br/>đầu vào] --> B[01 Lập trình]
    B --> C[02 Toán]
    C --> D[03 ML cổ điển]
    D --> E[04 Deep learning]
    E --> F[05 Transformer<br/>và LLM]
    F --> G[06 Backend<br/>cho AI]
    G --> H[07 Ứng dụng LLM]
    H --> I[08 Vận hành]
    I --> J[09 Đồ án]
    D -.kỹ năng đánh giá.-> H
    J --> K[10 Chuẩn đội ngũ giỏi]
```

| Chương | Thời lượng | Bạn làm được gì sau chương này |
|---|---|---|
| [00 – Kiểm tra đầu vào](00-kiem-tra-dau-vao.md) | 2 giờ | Biết mình nên bắt đầu từ chương nào |
| [01 – Lập trình](01-lap-trinh.md) | 4 tuần | Viết pipeline dữ liệu có test, tái lập được trên máy khác |
| [02 – Toán](02-toan.md) | 5 tuần | Tự suy ra gradient và kiểm tra nó bằng số |
| [03 – ML cổ điển](03-ml-co-dien.md) | 8 tuần | Đưa một bài toán từ dữ liệu thô đến model được đánh giá đúng cách |
| [04 – Deep learning](04-deep-learning.md) | 7 tuần | Tự viết backprop; huấn luyện và gỡ lỗi mạng nơ-ron |
| [05 – Transformer và LLM](05-transformer-llm.md) | 7 tuần | Tự code một GPT nhỏ và LoRA; hiểu LLM được tạo ra thế nào |
| [06 – Backend cho AI](06-backend.md) | 4 tuần | Dựng dịch vụ có xác thực, việc chạy lâu, streaming, chịu được lỗi |
| [07 – Ứng dụng LLM](07-ung-dung-llm.md) | 8 tuần | Xây RAG và agent có bộ eval chứng minh chất lượng |
| [08 – Vận hành](08-van-hanh.md) | 5 tuần | Phục vụ model có giám sát, giới hạn chi phí và rollback |
| [09 – Đồ án](09-do-an.md) | 6 tuần | Có một sản phẩm hoàn chỉnh để người khác dùng và chấm |
| [10 – Chuẩn của đội ngũ giỏi](10-chuan-doi-ngu-gioi.md) | song song | Thiết kế hệ thống, viết tài liệu, đọc paper, phỏng vấn |

**→ [Lịch học theo tuần](lich-hoc.md):** tuần nào đọc mục nào, làm bài nào, nộp gì.

> **Đang soạn:** chương 05, 08 và lời giải chương 04, 05, 08. Link tới các phần này chưa mở được.

**Thời gian:** khoảng 650 giờ (ước lượng, chưa đo trên người học nào), chia thành 54 tuần ở nhịp 12 giờ. Học 10 giờ mỗi tuần thì khoảng 65 tuần; 5–7 giờ mỗi tuần thì khoảng hai năm. Nên dự trù thêm 4–6 tuần, chưa tính nghỉ. Ở phần bài ★★★, mỗi chương chỉ bắt buộc một bài. Làm giao diện bằng TypeScript là tùy chọn, tối đa 1 tuần, nằm ngoài 54 tuần.

Lời giải nằm riêng trong [loi-giai/](loi-giai/README.md). Chỉ mở sau khi đã tự làm ít nhất 30 phút.

Mẫu tài liệu (design doc, báo cáo eval, model card, ghi chú paper, postmortem) nằm trong [mau/](mau).

## Cách học

Mỗi tuần đọc gì, làm gì, cuối tuần phải có gì: theo [lịch học theo tuần](lich-hoc.md).

1. **Làm bài kiểm tra đầu vào trước.** Phần nào đạt thì bỏ qua, đừng học lại từ đầu vì cảm giác an toàn.
2. **Đọc một mục, đóng tài liệu, viết lại từ trí nhớ.** Không viết lại được nghĩa là chưa hiểu.
3. **Gõ lại code, đừng copy.** Sau đó cố tình làm hỏng nó: đổi dấu gradient, bỏ chuẩn hóa, tăng learning rate gấp 100 lần. Quan sát triệu chứng.
4. **Dự đoán trước khi chạy.** Ghi con số bạn nghĩ sẽ ra, rồi so với kết quả. Chỗ lệch là chỗ cần học.
5. **Giữ nhật ký thí nghiệm.** Mỗi lần chạy ghi: giả thuyết, thay đổi, kết quả, kết luận.
6. **Không qua cổng thì không đi tiếp.** Mỗi cổng ghi rõ thời gian, từ 2 giờ đến một ngày, và bạn được dùng gì.

**Nhịp một tuần gợi ý (11 giờ):** 4 giờ lý thuyết, 5 giờ code và bài tập, 1 giờ ôn lại chương cũ, 1 giờ viết nhật ký hoặc giải thích lại cho người khác.

## Cài đặt

Cần Python 3.12 trở lên. **Mọi lệnh trong khóa này chạy từ thư mục `ai-engineer/`.**

```bash
git clone https://github.com/longpl-1902/docs-learning.git
cd docs-learning/ai-engineer
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q
```

Mọi script trong `code/` chạy được bằng CPU.

**Windows:** khi đầu ra đi qua pipe hoặc ghi vào file, script có thể dừng hẳn với `UnicodeEncodeError`. Đặt biến này trước khi chạy:

```powershell
$env:PYTHONUTF8=1
```

Nếu PowerShell không cho chạy `Activate.ps1`, cho phép trong riêng cửa sổ đang mở rồi kích hoạt lại:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

**Linux:** `pip` mặc định có thể tải bản torch kèm CUDA rất nặng. Muốn bản CPU thì chạy lệnh sau trước `pip install -r requirements.txt` (chưa thử trên Linux):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Phiên bản đã dùng khi soạn:

| Thành phần | Phiên bản |
|---|---|
| Python | 3.12 |
| numpy | 2.5.5 |
| pandas | 3.1.2 |
| scipy | 1.18.1 |
| scikit-learn | 1.10.0 |
| torch | 2.16.0 (CPU) |
| fastapi | 0.168.4 |
| anthropic | 2.25.0 |
| mcp | 2.4.1 |
| httpx2 | 2.18.2 |

## Bảng theo dõi

- [ ] 00 – Đã làm bài kiểm tra đầu vào, biết điểm bắt đầu
- [ ] 01 – Qua cổng lập trình
- [ ] 02 – Qua cổng toán
- [ ] 03 – Qua cổng ML cổ điển
- [ ] 04 – Qua cổng deep learning
- [ ] 05 – Qua cổng Transformer và LLM
- [ ] 06 – Qua cổng backend
- [ ] 07 – Qua cổng ứng dụng LLM
- [ ] 08 – Qua cổng vận hành
- [ ] 09 – Đồ án đạt từ 80/100 theo rubric
- [ ] 10 – Có 2 design doc, 6 ghi chú paper, 3 buổi phỏng vấn thử
