# Design doc: `<tên hệ thống>`

Người viết: `<bạn>` · Người review: `<ai>` · Ngày: `<ngày>` · Trạng thái: `<nháp / đang review / đã chốt>`

Viết trước khi code phần lớn. Người chưa nghe bạn kể phải hiểu được. Bỏ các dòng giải thích in nghiêng khi nộp.

## 1. Tóm tắt
*Vì sao cần: người bận chỉ đọc mục này.*

`<Ba đến năm câu: vấn đề, cách giải, quyết định bạn cần người review đồng ý.>`

## 2. Người dùng và quyết định
*Vì sao cần: không có quyết định nào thay đổi thì không cần xây.*

- Người dùng: `<vai trò, số người, tần suất dùng>`
- Quyết định thay đổi nhờ hệ thống: `<quyết định>`
- Hôm nay họ làm thế nào: `<cách làm, thời gian, lỗi hay gặp>`
- Sai kiểu nào đắt hơn: `<kiểu sai, hậu quả>`

## 3. Phạm vi và điều không làm
*Vì sao cần: chặn việc phình ra và kỳ vọng ngầm.*

- Làm: `<...>`
- Không làm: `<...>`

## 4. Tiêu chí chấp nhận
*Vì sao cần: chốt trước khi thấy kết quả thì không tự nới được.*

| Metric | Ngưỡng | Đo bằng gì | Cỡ mẫu |
|---|---|---|---|
| `<metric>` | `<ngưỡng>` | `<tập test, cách chấm>` | `<n>` |

## 5. Dữ liệu
*Vì sao cần: quyền sử dụng và chất lượng quyết định mọi thứ phía sau.*

- Nguồn và giấy phép: `<nguồn, giấy phép, được phép làm gì>`
- Dữ liệu nhạy cảm và ai được xem: `<...>`
- Cách chia dev và test: `<theo dự án, khách hàng, thời gian...>`

## 6. Baseline
*Vì sao cần: không có nó thì không biết hệ thống đáng giá bao nhiêu.*

`<Luật đơn giản hoặc cách người đang làm. Điểm số nếu đã đo, nếu chưa thì ghi "chưa đo".>`

## 7. Kiến trúc
*Vì sao cần: người review thấy được luồng dữ liệu và ranh giới quyền.*

```mermaid
flowchart LR
    U[Người dùng] --> A[Dịch vụ] --> D[(Kho dữ liệu)]
```

`<Thay sơ đồ bằng thành phần của bạn. Mỗi khối một câu: nhận gì, trả gì.>`

## 8. Ước lượng
*Vì sao cần: phát hiện phương án không khả thi trước khi xây.*

| Đại lượng | Phép tính | Giả định và cách kiểm |
|---|---|---|
| `<dung lượng, token, chi phí, thời gian>` | `<phép tính>` | `<giả định>` |

## 9. Phương án đã loại
*Vì sao cần: người sau khỏi đề xuất lại, người review thấy bạn đã cân nhắc.*

- `<phương án>`: loại vì `<lý do>`; sẽ xem lại nếu `<điều kiện>`.

## 10. Hỏng ở đâu và xử lý thế nào
*Vì sao cần: lỗi nghĩ trước rẻ hơn lỗi gặp khi chạy.*

| Chế độ hỏng | Phát hiện bằng | Phản ứng |
|---|---|---|
| `<hỏng gì>` | `<log, metric, người dùng báo>` | `<rollback, từ chối trả lời, báo người>` |

## 11. Bảo mật, vận hành, rủi ro còn lại
*Vì sao cần: đây là phần khó thêm vào sau.*

- Quyền của người dùng và của hệ thống: `<...>`
- Phát hành, giám sát, rollback: `<...>`
- Câu hỏi chưa trả lời được: `<...>`
